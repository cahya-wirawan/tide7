"""Tests for TIDE-7.  Run with pytest, or directly: python tests/test_tide7.py"""

import copy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from tide7 import (DiffusionLossModule, Tide7, Tide7Config, delta_scan,
                   delta_scan_chunked, diffusion_loss, generate, preset)


def small_model(num_experts: int = 2, **overrides) -> Tide7:
    torch.manual_seed(0)
    config = Tide7Config(
        vocab_size=40, d_model=64, n_layer=4, n_head=4, head_dim=16,
        block_size=16, max_len=256, num_experts=num_experts,
        head_rank=32, decay_rank=8, **overrides,
    )
    return Tide7(config)


def test_delta_scan_matches_manual_recurrence():
    torch.manual_seed(1)
    B, L, H, Dh = 2, 7, 3, 5
    k = F.normalize(torch.randn(B, L, H, Dh), dim=-1)
    a = F.normalize(torch.randn(B, L, H, Dh), dim=-1)
    v, r = torch.randn(B, L, H, Dh), torch.sigmoid(torch.randn(B, L, H, Dh))
    alpha = torch.rand(B, L, H, Dh) * 0.9 + 0.05
    write, erase = torch.rand(B, L, H), torch.rand(B, L, H)
    out, final = delta_scan(k, v, r, a, alpha, write, erase)

    state = torch.zeros(B, H, Dh, Dh)
    expected = []
    for t in range(L):
        state = state * alpha[:, t][:, :, None, :]
        state = state - erase[:, t][:, :, None, None] * \
            torch.einsum("bhvk,bhk->bhv", state, a[:, t])[:, :, :, None] * \
            a[:, t][:, :, None, :]
        state = state + write[:, t][:, :, None, None] * \
            v[:, t][:, :, :, None] * k[:, t][:, :, None, :]
        expected.append(torch.einsum("bhvk,bhk->bhv", state, r[:, t]))
    assert torch.allclose(out, torch.stack(expected, dim=1), atol=1e-6)
    assert torch.allclose(final, state, atol=1e-6)


def _scan_inputs(B=2, L=53, H=4, Dh=16, alpha_lo=0.02, alpha_hi=0.99, seed=7):
    torch.manual_seed(seed)
    k = F.normalize(torch.randn(B, L, H, Dh), dim=-1)
    a = F.normalize(torch.randn(B, L, H, Dh), dim=-1)
    v = torch.randn(B, L, H, Dh)
    r = torch.sigmoid(torch.randn(B, L, H, Dh))
    alpha = torch.rand(B, L, H, Dh) * (alpha_hi - alpha_lo) + alpha_lo
    write, erase = torch.rand(B, L, H), torch.rand(B, L, H)
    init = torch.randn(B, H, Dh, Dh) * 0.1
    return k, v, r, a, alpha, write, erase, init


def test_chunked_scan_matches_sequential():
    # Includes strong decay (alpha down to 0.02), non-divisible length,
    # and a non-zero initial state.
    inputs = _scan_inputs()
    out_ref, state_ref = delta_scan(*inputs)
    for chunk_size in (1, 7, 16, 32):
        out, state = delta_scan_chunked(*inputs, chunk_size=chunk_size)
        assert torch.allclose(out, out_ref, atol=1e-5), chunk_size
        assert torch.allclose(state, state_ref, atol=1e-5), chunk_size


def test_chunked_scan_gradients_match():
    k, v, r, a, alpha, write, erase, init = _scan_inputs(L=48)
    grads = []
    for fn in (delta_scan, lambda *x: delta_scan_chunked(*x, chunk_size=16)):
        kk = k.clone().requires_grad_()
        vv = v.clone().requires_grad_()
        aa = alpha.clone().requires_grad_()
        out, state = fn(kk, vv, r, a, aa, write, erase, init)
        (out.sum() + state.sum()).backward()
        grads.append((kk.grad, vv.grad, aa.grad))
    for ref, got in zip(grads[0], grads[1]):
        assert torch.allclose(ref, got, atol=1e-4)


def test_chunked_scan_stable_at_maximum_decay():
    """Strongest decay the model can emit: finite, and equal to the reference."""
    from tide7.model import MAX_DECAY

    mix = small_model().blocks[0].time_mix
    with torch.no_grad():
        mix.decay_base.fill_(100.0)
    floor = mix.decay_alpha(torch.randn(1, 2, 64), torch.tensor([0.5]), torch.zeros(1, 2))
    assert torch.allclose(floor, torch.full_like(floor, torch.tensor(-MAX_DECAY).exp()))

    k, v, r, a, alpha, write, erase, init = _scan_inputs(L=64)
    results = []
    for fn in (delta_scan, delta_scan_chunked):  # default chunk size, 32
        leaves = [x.clone().requires_grad_() for x in
                  (k, v, r, a, torch.full_like(alpha, floor.max().item()), write, erase, init)]
        out, state = fn(*leaves)
        (out.sum() + state.sum()).backward()
        results.append([out, state] + [x.grad for x in leaves])
    for ref, got in zip(*results):
        assert torch.isfinite(got).all()
        # Relative to each tensor's scale: alpha gradients are large here, and
        # float32 rounding of the log-decays costs about 2e-5.
        assert (ref - got).abs().max() <= 1e-4 * ref.abs().max()


def test_chunked_scan_half_precision_and_cap():
    inputs = [x.half() if x.is_floating_point() else x for x in _scan_inputs(L=32)]
    out, state = delta_scan_chunked(*inputs, chunk_size=16)
    assert out.dtype == torch.float16 and torch.isfinite(out.float()).all()
    try:
        delta_scan_chunked(*_scan_inputs(L=8), chunk_size=64)
        raise AssertionError("chunk_size > 32 must be rejected")
    except ValueError:
        pass


def test_model_scan_modes_agree():
    torch.manual_seed(0)
    models = []
    for mode in ("sequential", "chunked"):
        model = small_model()
        model.config.scan_mode = mode
        models.append(model.eval())
    models[1].load_state_dict(models[0].state_dict())
    x = torch.randint(0, 41, (2, 24))
    with torch.no_grad():
        hidden = [m(x, t=torch.tensor([0.7, 0.3])).hidden for m in models]
    assert torch.allclose(hidden[0], hidden[1], atol=1e-5)


def test_forward_shapes_and_active_logits():
    model = small_model()
    x = torch.randint(0, 41, (3, 20))  # includes mask id 40
    out = model(x, t=torch.rand(3))
    assert out.logits.shape == (3, 20, 40)  # no [MASK] logit
    assert out.confidence_logits.shape == (3, 20)
    positions = torch.zeros(3, 20, dtype=torch.bool)
    positions[:, :5] = True
    active = model(x, t=torch.rand(3), logit_positions=positions)
    assert active.logits.shape == (15, 40)  # factorised head, active only


def test_noise_adaptive_decay_direction():
    """Higher noise -> alpha closer to 1 (longer horizon), at init."""
    model = small_model()
    mix = model.blocks[0].time_mix
    x = torch.randn(2, 6, model.config.d_model)
    uncertainty = torch.zeros(2, 6)
    alpha_low = mix.decay_alpha(x, torch.tensor([0.05, 0.05]), uncertainty)
    alpha_high = mix.decay_alpha(x, torch.tensor([0.95, 0.95]), uncertainty)
    assert (alpha_high > alpha_low).all()
    # Uncertainty shortens the horizon.
    alpha_uncertain = mix.decay_alpha(x, torch.tensor([0.5, 0.5]),
                                      torch.ones(2, 6))
    alpha_certain = mix.decay_alpha(x, torch.tensor([0.5, 0.5]), uncertainty)
    assert (alpha_uncertain < alpha_certain).all()


def test_masked_tokens_barely_write():
    """A revealed token must influence later positions far more than a mask."""
    model = small_model().eval()
    base = torch.full((1, 12), model.mask_id)
    with_token = base.clone()
    with_token[0, 0] = 5
    with torch.no_grad():
        hidden_mask = model(base, t=torch.tensor([0.9])).hidden[0, 8]
        hidden_token = model(with_token, t=torch.tensor([0.9])).hidden[0, 8]
    assert (hidden_token - hidden_mask).norm() > 1e-3


def test_bidirectional_scan_matches_two_scans():
    """The doubled-batch scan equals separate forward and backward scans."""
    from tide7 import model as model_module

    mix = small_model().blocks[0].time_mix
    captured = []
    original = model_module.run_delta_scan

    def spy(config, *args):
        captured.append(args)
        return original(config, *args)

    x, t = torch.randn(3, 20, 64), torch.rand(3)
    gate, uncertainty = torch.rand(3, 20), torch.rand(3, 20)
    states = torch.randn(2, 3, 4, 16, 16) * 0.1
    for prefix, suffix in ((None, None), (states[0], None), (None, states[1]),
                           (states[0], states[1])):
        captured.clear()
        model_module.run_delta_scan = spy
        try:
            out, final = mix(x, t, gate, uncertainty, prefix, suffix)
        finally:
            model_module.run_delta_scan = original
        (args,) = captured  # one scan for both directions
        inputs = [y[:3] for y in args[:7]]
        assert all(torch.equal(y[3:], y[:3].flip(1)) for y in args[:7])
        fwd, expected_final = delta_scan(*inputs, prefix)
        bwd, _ = delta_scan(*(y.flip(1) for y in inputs), suffix)
        xr = model_module.neighbour_mix(x, mix.mu)[0]
        g = torch.sigmoid(mix.Wgate(xr)).view(3, 20, 4, 16)
        expected = mix.Wo((g * fwd + (1 - g) * bwd.flip(1)).reshape(3, 20, 64))
        assert torch.allclose(out, expected, atol=1e-5)
        assert torch.allclose(final, expected_final, atol=1e-5)


def test_bidirectional_context():
    model = small_model().eval()
    x = torch.full((1, 12), model.mask_id)
    x[0, 0] = 3
    with torch.no_grad():
        before = model(x, t=torch.tensor([0.9])).hidden[0, 5]
        x[0, 11] = 7
        after = model(x, t=torch.tensor([0.9])).hidden[0, 5]
    assert not torch.allclose(before, after, atol=1e-6)


def test_local_global_pattern():
    config = preset("base", vocab_size=1000)
    kinds = ["global" if config.is_global_layer(i) else "local"
             for i in range(config.n_layer)]
    assert kinds.count("global") == 6 and kinds.count("local") == 18


def test_loss_backward_with_all_terms():
    model = small_model()
    ema = copy.deepcopy(model).eval()
    x0 = torch.randint(0, 40, (4, 32))  # 16 context + 16 target block
    loss = diffusion_loss(
        model, x0, context_len=16, ema_model=ema,
        consistency_weight=1.0, calibration_weight=0.1, self_cond_prob=1.0,
    )
    loss.total.backward()
    for value in [loss.total, loss.diffusion, loss.consistency,
                  loss.calibration, loss.aux]:
        assert torch.isfinite(value)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_ddp_loss_matches_plain_loss():
    """DDP around the loss module: all loss terms, two steps, same gradients."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    plain = small_model()
    wrapped = copy.deepcopy(plain)
    ema = copy.deepcopy(plain).eval()
    x0 = torch.randint(0, 40, (4, 32))
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group("gloo", init_method=f"file://{tmp}/init",
                                rank=0, world_size=1)
        try:
            ddp = DDP(DiffusionLossModule(wrapped), find_unused_parameters=True)
            # self_cond_prob=0 leaves self_cond_proj unused in the first step.
            for self_cond_prob in (0.0, 1.0):
                kwargs = dict(context_len=16, ema_model=ema, consistency_weight=1.0,
                              self_cond_prob=self_cond_prob)
                for loss_fn in (DiffusionLossModule(plain), ddp):
                    torch.manual_seed(3)
                    loss_fn(x0, **kwargs).total.backward()
        finally:
            dist.destroy_process_group()
    for (name, p), q in zip(plain.named_parameters(), wrapped.parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, atol=1e-6), name


def test_prefix_states_condition_next_block():
    model = small_model().eval()
    block = torch.full((1, 16), model.mask_id)
    with torch.no_grad():
        plain = model(block, t=torch.tensor([1.0])).hidden
        states = model.encode_states(torch.randint(0, 40, (1, 10)))
        assert len(states) == model.config.n_layer
        conditioned = model(block, t=torch.tensor([1.0]),
                            prefix_states=states, position_offset=10).hidden
    assert not torch.allclose(plain, conditioned, atol=1e-6)


def test_scan_reset_starts_rows_again():
    """Reset rows equal a fresh scan from reset_at on; the others are untouched.
    reset_at 13 is not a multiple of any chunk size used."""
    inputs = _scan_inputs(B=3, L=40)
    rows = torch.tensor([False, True, True])
    plain_out, plain_state = delta_scan(*inputs)
    tail_out, tail_state = delta_scan(*[x[1:, 13:] for x in inputs[:7]])
    for scan in (delta_scan, *(lambda *a, c=c, **kw: delta_scan_chunked(*a, chunk_size=c, **kw)
                               for c in (1, 8, 32))):
        out, state = scan(*inputs, reset_at=13, reset_rows=rows)
        assert torch.allclose(out[0], plain_out[0], atol=1e-5)
        assert torch.allclose(state[0], plain_state[0], atol=1e-5)
        assert torch.allclose(out[1:, :13], plain_out[1:, :13], atol=1e-5)
        assert torch.allclose(out[1:, 13:], tail_out, atol=1e-5)
        assert torch.allclose(state[1:], tail_state, atol=1e-5)


def test_fla_scan_matches_sequential():
    """The fla kernel (CUDA only; skipped otherwise) computes the same scan,
    with a starting state and several resets, to TF32 accuracy, gradients
    included."""
    try:
        import fla  # noqa: F401
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    from tide7.fla_scan import delta_scan_fla

    inputs = [x.cuda().double().requires_grad_() for x in _scan_inputs(B=3, L=70, Dh=32)]
    weights = torch.randn(3, 70, 4, 32, device="cuda", dtype=torch.float64)
    results = []
    for scan, rows in ((delta_scan, torch.tensor([False, True, True], device="cuda")),
                       (delta_scan_fla, slice(1, None))):
        out, state = scan(*inputs, reset_at=(0, 29, 50), reset_rows=rows)
        grads = torch.autograd.grad((out * weights).sum() + state.sum(), inputs)
        results.append((out, state, grads))
    (out0, state0, grads0), (out1, state1, grads1) = results

    def close(x, ref):
        return ((x - ref).abs().max() / ref.abs().max()).item() < 1e-2

    assert close(out1, out0) and close(state1, state0)
    assert all(close(g1, g0) for g0, g1 in zip(grads0, grads1))


def _nonzero_model(scan_mode: str, num_experts: int, dtype=torch.float32, **overrides) -> Tide7:
    """Small model with its zero-initialised layers (FiLM, decay, self-
    conditioning) made non-zero, so that every path affects the output."""
    model = small_model(num_experts, **overrides)
    model.config.scan_mode, model.config.chunk_size = scan_mode, 8
    model = model.to(dtype)
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(0, 0.05)
    return model


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _assert_same_grads(g1, g2, tol, label=""):
    """Each gradient's largest difference within ``tol`` of its largest entry."""
    assert g1.keys() == g2.keys()
    for name in g1:
        scale = g2[name].abs().max().item()
        assert (g1[name] - g2[name]).abs().max().item() <= tol * scale + 1e-30, (label, name)


def test_single_pass_matches_two_passes():
    """Context and block in one pass (forward(context=...)) give the same
    outputs and gradients as encoding the context first, to float64 rounding.
    It fails if the token shift, the backward scan or FiLM crosses from the
    block into the context.  Lengths 20 + 12 do not fit chunks of 8; with
    block-local context the context is two segments (4 + 16)."""
    from tide7.diffusion import _prefix_states_with_grad

    for scan_mode, num_experts, local in (("sequential", 0, False), ("chunked", 0, False),
                                          ("chunked", 2, False), ("sequential", 0, True),
                                          ("chunked", 2, True)):
        model = _nonzero_model(scan_mode, num_experts, torch.float64,
                               block_local_context=local, absolute_positions=not local)
        torch.manual_seed(1)
        B, C, L = 3, 20, 12
        context, target = torch.randint(0, 40, (B, C)), torch.randint(0, 40, (B, L))
        masked = torch.rand(B, L) < 0.5
        x_t = torch.where(masked, torch.full_like(target, model.mask_id), target)
        kwargs = dict(t=torch.rand(B, dtype=torch.float64), revealed=~masked,
                      confidence=(~masked).double(),
                      self_cond_ids=torch.randint(0, 40, (B, L)),
                      self_cond_conf=torch.rand(B, L, dtype=torch.float64))
        kwargs["dt"] = kwargs["t"] / 2
        weights = torch.randn(B, L, 40, dtype=torch.float64)
        results = []
        for single in (False, True):
            model.zero_grad()
            if single:
                out = model(x_t, context=context, **kwargs)
            else:
                out = model(x_t, prefix_states=_prefix_states_with_grad(model, context),
                            position_offset=C, **kwargs)
            ((out.logits * weights).sum() + out.confidence_logits.sum()
             + out.aux_loss).backward()
            results.append((out.logits.detach(), out.aux_loss.detach(), _grads(model)))
        (logits0, aux0, grads0), (logits1, aux1, grads1) = results
        assert torch.allclose(logits0, logits1, atol=1e-12), scan_mode
        assert torch.allclose(aux0, aux1, atol=1e-12)
        assert grads0.keys() == grads1.keys()
        for name in grads0:
            assert torch.allclose(grads0[name], grads1[name], atol=1e-10), (scan_mode, name)


def test_scan_several_resets():
    """Restarts at several positions (one at 0, none on a chunk boundary of
    8): reset rows equal fresh scans of each piece, the others are untouched."""
    inputs = _scan_inputs(B=2, L=40)
    rows = torch.tensor([False, True])
    resets = (0, 5, 13, 30)
    plain_out, plain_state = delta_scan(*inputs)
    pieces = [delta_scan(*[x[1:, a:b] for x in inputs[:7]])
              for a, b in zip(resets, (*resets[1:], 40))]
    for scan in (delta_scan, lambda *a, **kw: delta_scan_chunked(*a, chunk_size=8, **kw)):
        out, state = scan(*inputs, reset_at=resets, reset_rows=rows)
        assert torch.allclose(out[0], plain_out[0], atol=1e-5)
        assert torch.allclose(state[0], plain_state[0], atol=1e-5)
        assert torch.allclose(out[1:], torch.cat([o for o, _ in pieces], 1), atol=1e-5)
        assert torch.allclose(state[1:], pieces[-1][1], atol=1e-5)


def test_block_local_states_carry():
    """With block-local context, encoding a context in one call gives the
    same states as adding it block by block, as generation with a carried
    state does: first the part before the last whole blocks, then each block.
    Without it they differ (the backward direction sees the whole context)."""
    for local in (True, False):
        model = _nonzero_model("chunked", 0, torch.float64, block_local_context=local,
                               absolute_positions=False).eval()
        context = torch.randint(0, 40, (2, 70))   # 6 + 4 blocks of 16
        whole = model.encode_states(context)
        states = model.encode_states(context[:, :6])
        for start in range(6, 70, 16):
            states = model.encode_states(context[:, start:start + 16], prefix_states=states)
        same = all(torch.allclose(a, b, atol=1e-12) for a, b in zip(whole, states))
        assert same == local


def test_block_states_match_prefix_encoding():
    """block_states, from one pass, gives the state coming into every block
    that encoding each prefix of whole blocks gives, with the same gradients.
    It fails if the chained rows are linked wrongly (transition, offset or
    readout of the incoming state)."""
    from tide7.diffusion import _prefix_states_with_grad

    for scan_mode, num_experts in (("sequential", 0), ("chunked", 0), ("chunked", 2)):
        model = _nonzero_model(scan_mode, num_experts, torch.float64,
                               block_local_context=True, absolute_positions=False)
        x = torch.randint(0, 40, (2, 64))   # 4 blocks of 16
        weights = [torch.randn(2, 4, 4, 16, 16, dtype=torch.float64) for _ in model.blocks]
        results = []
        for chained in (True, False):
            model.zero_grad()
            if chained:
                states = [s.view(2, 4, 4, 16, 16) for s in model.block_states(x)]
            else:
                per_block = [_prefix_states_with_grad(model, x[:, :16 * j]) for j in range(1, 4)]
                states = [torch.stack([torch.zeros(2, 4, 16, 16, dtype=torch.float64),
                                       *(p[i] for p in per_block)], 1)
                          for i in range(len(model.blocks))]
            sum((s * w).sum() for s, w in zip(states, weights)).backward()
            results.append((states, _grads(model)))
        (s1, g1), (s2, g2) = results
        assert all(torch.allclose(a, b, atol=1e-11) for a, b in zip(s1, s2)), scan_mode
        assert s1[0][:, 0].abs().max() == 0 and s1[-1][:, 3].abs().max() > 0.01
        # The router's softmax runs in float32, so with experts the gradients
        # agree only to float32 rounding (the states still to float64).
        _assert_same_grads(g1, g2, 1e-6 if num_experts else 1e-12, (scan_mode, num_experts))


def test_all_blocks_loss_matches_each_block_as_target():
    """diffusion_loss(all_blocks=True) equals denoising each block separately
    after its clean prefix (fully masked, same dt), in value and gradients.
    The loss takes cross-entropy in float32, hence float32 tolerances; the
    states are checked in float64 by test_block_states_match_prefix_encoding."""
    from tide7.diffusion import _prefix_states_with_grad

    model = _nonzero_model("chunked", 0, torch.float64, block_local_context=True,
                           absolute_positions=False)
    x0 = torch.randint(0, 40, (2, 48))   # 3 blocks of 16
    t = torch.ones(6, dtype=torch.float64)   # every token masked
    torch.manual_seed(5)
    loss = diffusion_loss(model, x0, all_blocks=True, t=t, calibration_weight=0.0)
    loss.diffusion.backward()
    g_all = _grads(model)
    torch.manual_seed(5)
    dt = (1.0 / 2.0 ** torch.randint(0, 4, (6,)).double()).view(2, 3)

    model.zero_grad()
    per_block = []
    for j in range(3):
        target = x0[:, 16 * j:16 * (j + 1)]
        out = model(torch.full_like(target, model.mask_id), t=torch.ones(2, dtype=torch.float64),
                    dt=dt[:, j], prefix_states=_prefix_states_with_grad(model, x0[:, :16 * j])
                    if j else None)
        per_block.append(F.cross_entropy(out.logits.reshape(-1, 40), target.reshape(-1)))
    reference = torch.stack(per_block).mean()
    reference.backward()
    assert torch.allclose(loss.diffusion, reference, rtol=1e-6, atol=0)
    _assert_same_grads(g_all, _grads(model), 1e-6)


def test_codec_round_trips():
    """Characters and a byte-level BPE tokenizer (if installed) map text to ids
    and back; the checkpoint's stored form gives the same tokenizer."""
    from tide7.codec import EOT, Codec

    codec = Codec.from_checkpoint({"chars": list(" abc")})
    assert codec.decode(codec.encode("cab a")) == "cab a" and codec.decode([9]) == "\ufffd"
    try:
        codec.encode("abd")
        raise AssertionError("unknown characters must be rejected")
    except ValueError:
        pass
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError:
        return
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["The tide comes in.", "Café 2024 — tide!"] * 50,
        trainer=trainers.BpeTrainer(vocab_size=300, special_tokens=[EOT],
                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                    show_progress=False))
    codec = Codec(tokenizer=tokenizer)
    stored = Codec.from_checkpoint({"chars": None, "tokenizer": codec.to_json()})
    text = "The café tide 2024 🙂"
    ids = stored.encode(text)
    assert ids == codec.encode(text) and stored.decode(ids) == text
    assert stored.decode(ids + [tokenizer.token_to_id(EOT)]) == text + EOT
    assert Codec.from_checkpoint({"chars": None}) is None


def test_no_positions_has_no_length_limit():
    model = small_model(0, absolute_positions=False).eval()
    assert model.pos is None and not any("pos." in n for n in model.state_dict())
    with torch.no_grad():
        model(torch.randint(0, 40, (1, 300)), t=torch.tensor([0.5]))   # max_len is 256
    ids = generate(model, [1, 2, 3], max_new_tokens=300, steps_per_block=2, seed=0)
    assert ids.numel() == 303
    # Re-encoding a window longer than max_len is fine without positions.
    ids = generate(model, list(range(1, 40)) * 8, max_new_tokens=8, steps_per_block=2,
                   seed=0, context_len=300)
    assert ids.numel() == 320
    # Saved configs from before these options keep positions and full context.
    old = {k: v for k, v in vars(small_model(0).config).items()
           if k not in ("absolute_positions", "block_local_context")}
    config = Tide7Config.from_dict(old)
    assert config.absolute_positions and not config.block_local_context


def test_diffusion_loss_single_pass():
    """diffusion_loss gives the same loss and gradients either way, with and
    without self-conditioning; models without ``accepts_context`` and the
    consistency loss keep the two passes."""
    for self_cond_prob in (0.0, 1.0):
        model = _nonzero_model("chunked", 2)
        x0 = torch.randint(0, 40, (3, 36))
        results = []
        for single in (False, True):
            model.zero_grad()
            torch.manual_seed(2)
            out = diffusion_loss(model, x0, context_len=20,
                                 self_cond_prob=self_cond_prob, single_pass=single)
            out.total.backward()
            results.append((out.total.detach(), _grads(model)))
        (loss0, grads0), (loss1, grads1) = results
        assert torch.allclose(loss0, loss1, atol=1e-6)
        for name in grads0:
            assert torch.allclose(grads0[name], grads1[name], atol=1e-5, rtol=1e-4), name

    model = small_model(0)
    ema_model = copy.deepcopy(model)
    calls = _record_forward_calls(model)
    diffusion_loss(model, torch.randint(0, 40, (2, 26)), context_len=10)
    assert len(calls) == 1 and calls[0][1]["context"].shape == (2, 10)
    calls.clear()
    diffusion_loss(model, torch.randint(0, 40, (2, 26)), context_len=10,
                   ema_model=ema_model, consistency_weight=1.0)
    assert calls[0][1]["return_states"]
    assert all(kwargs.get("context") is None for _, kwargs in calls)


def test_transformer_baseline_matches_interface():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
    from transformer_baseline import TransformerDenoiser

    tide = small_model(num_experts=0)
    model = TransformerDenoiser(tide.config)
    assert abs(model.num_parameters() / tide.num_parameters() - 1) < 0.01
    diffusion_loss(model, torch.randint(0, 40, (4, 32)), context_len=16,
                   self_cond_prob=1.0).total.backward()
    assert model.blocks[0].Wqkv.weight.grad.abs().sum() > 0

    model.eval()
    context, block = torch.randint(0, 40, (2, 16)), torch.full((2, 16), model.mask_id)
    t = torch.ones(2)
    with torch.no_grad():
        def hidden(ctx, blk):
            return model(blk, t=t, prefix_states=model.encode_states(ctx),
                         position_offset=16).hidden
        base = hidden(context, block)
        other = context.clone()
        other[:, 0] = (other[:, 0] + 1) % 40
        assert not torch.allclose(base, hidden(other, block), atol=1e-6)
        late = block.clone()
        late[:, -1] = 3
        assert not torch.allclose(base[:, 0], hidden(context, late)[:, 0], atol=1e-6)
    ids = generate(model, [1, 2, 3], max_new_tokens=20, steps_per_block=2, seed=0)
    assert ids.shape == (23,)


def test_generation_quality_score():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
    from generation_quality import score

    vocabulary = {"house", "river", "nine"}
    # First and last words are skipped; "the" and "zx" are too short.
    real, error, distinct, n = score(
        ["xx house the river qwer nine yy", "ab nine nine zx nine cd"], vocabulary)
    assert n == 7
    assert abs(real - 6 / 7) < 1e-9 and abs(distinct - 4 / 7) < 1e-9
    assert error > 0
    assert score(["one two"], vocabulary) == (0.0, 0.0, 0.0, 0)


def test_generate_blockwise():
    model = small_model()
    ids = generate(model, prompt_ids=[1, 2, 3], max_new_tokens=40,
                   steps_per_block=4, temperature=0.0, seed=0)
    assert ids.shape == (43,)  # spans multiple 16-token blocks
    assert ids[:3].tolist() == [1, 2, 3]
    assert (ids != model.mask_id).all()
    assert ids.max() < model.config.vocab_size


def _record_forward_calls(model):
    calls = []
    forward = model.forward

    def spy(x, **kwargs):
        # Copies: the sampler updates some of these tensors in place later.
        calls.append((x.clone(), {k: v.clone() if torch.is_tensor(v) else v
                                  for k, v in kwargs.items()}))
        return forward(x, **kwargs)

    model.forward = spy
    return calls


def test_generate_passes_committed_tokens_as_certain():
    # Training only ever shows revealed tokens with confidence 1.
    model = small_model()
    model.self_cond_proj.weight.data.normal_()  # as if trained with self-conditioning
    calls = _record_forward_calls(model)
    generate(model, prompt_ids=[1, 2, 3], max_new_tokens=32, steps_per_block=4,
             temperature=0.0, seed=0)
    denoising = [kw for _, kw in calls if not kw.get("return_states")]
    assert len(denoising) == 8 and any(kw["revealed"].any() for kw in denoising)
    for kw in denoising:
        assert torch.equal(kw["confidence"], kw["revealed"].float())
        if kw["self_cond_conf"] is not None:
            assert (kw["self_cond_conf"][kw["revealed"]] == 1).all()


def test_generate_keeps_trained_positions():
    # Trained with 24 context tokens: every block must see the last 24 tokens
    # at positions [0, 24) and sit at [24, 40), even far past max_len (256).
    model = small_model()
    calls = _record_forward_calls(model)
    prompt = [1, 2, 3, 4, 5]
    ids = generate(model, prompt_ids=prompt, max_new_tokens=300,
                   steps_per_block=2, temperature=0.0, seed=0, context_len=24)
    assert ids.shape == (305,) and ids[:5].tolist() == prompt
    encoded = [(x, kw) for x, kw in calls if kw.get("return_states")]
    assert len(encoded) == -(-300 // 16)
    for block, (x, kw) in enumerate(encoded):
        end = 5 + 16 * block
        assert torch.equal(x[0], ids[max(0, end - 24):end])
        assert kw["position_offset"] + x.shape[1] == 24
        assert kw["prefix_states"] is None
    assert all(kw["position_offset"] == 24 for x, kw in calls
               if not kw.get("return_states"))
    # Without context_len, everything stays in the state at absolute positions.
    try:
        generate(model, prompt_ids=prompt, max_new_tokens=300, steps_per_block=2)
        raise AssertionError("absolute positions past max_len must be rejected")
    except ValueError:
        pass


def test_channel_mix_variants_and_old_configs():
    slim = small_model(num_experts=2)
    assert slim.config.d_ff == slim.config.expert_d_ff == 2 * slim.config.d_model
    assert slim.blocks[0].channel_mix.shared.Wr is not None
    assert all(e.Wr is None for e in slim.blocks[0].channel_mix.experts)

    # A config saved before expert_gated existed rebuilds the gated model.
    old = {**slim.config.__dict__, "d_ff": 256}
    del old["expert_gated"]
    classic = Tide7(Tide7Config.from_dict(old))
    assert classic.config.d_ff == 256
    assert all(e.Wr is not None for e in classic.blocks[0].channel_mix.experts)
    assert slim.num_parameters() < classic.num_parameters()
    # Current configs round-trip unchanged.
    assert Tide7Config.from_dict(slim.config.__dict__) == slim.config


def test_moe_aux_and_dense_mode():
    moe = small_model(num_experts=4)
    out = moe(torch.randint(0, 40, (2, 16)), t=torch.rand(2))
    assert out.aux_loss > 0
    dense = small_model(num_experts=0)
    out = dense(torch.randint(0, 40, (2, 16)), t=torch.rand(2))
    assert out.aux_loss == 0


def test_moe_trains_under_bf16_autocast():
    model = small_model(num_experts=4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = diffusion_loss(model, torch.randint(0, 40, (4, 32)), context_len=16)
    loss.total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None)


def test_scan_ignores_autocast():
    from tide7.model import run_delta_scan

    inputs = _scan_inputs()
    config = small_model().config
    for mode in ("sequential", "chunked"):
        config.scan_mode = mode
        plain = run_delta_scan(config, *inputs)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = run_delta_scan(config, *inputs)
        assert all(torch.equal(x, y) for x, y in zip(plain, mixed))


def test_compiled_blocks_match():
    # aot_eager traces forward and backward like the default backend, but skips
    # its slow code generation.
    x = torch.randint(0, 40, (4, 32))
    for num_experts in (0, 4):
        results = []
        for compiled in (False, True):
            torch.manual_seed(0)
            model = small_model(num_experts=num_experts)
            names = list(model.state_dict())
            if compiled:
                model.compile_blocks(backend="aot_eager")
            assert list(model.state_dict()) == names
            torch.manual_seed(1)
            loss = diffusion_loss(model, x, context_len=16, self_cond_prob=1.0)
            loss.total.backward()
            results.append([loss.total] + [p.grad for p in model.parameters()
                                           if p.grad is not None])
        assert len(results[0]) == len(results[1])
        assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*results))


def test_weight_decay_spares_memory_horizon():
    from train import param_groups

    model = small_model()
    decay, no_decay = param_groups(model, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    spared = {id(p) for p in no_decay["params"]}
    mix = model.blocks[0].time_mix
    assert all(id(p) in spared for p in (mix.decay_base, mix.beta, mix.eta))
    assert id(mix.Wk.weight) not in spared
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_validation_split_is_held_out():
    from train import TokenData, split_data

    data = torch.arange(1000)
    train, val = split_data(data, 0.1, seq_len=32)
    assert torch.equal(torch.cat([train, val]), data) and len(val) == 100
    assert TokenData(train, 32, seed=0).batch(500, "cpu").max() < 900
    assert TokenData(val, 32, seed=0).batch(500, "cpu").min() >= 900
    train, val = split_data(data, 0.0, seq_len=32)
    assert len(train) == 1000 and val is None
    for fraction in (0.01, 0.99, 1.0, -0.1):  # too short on one side, or invalid
        try:
            split_data(data, fraction, seq_len=32)
        except ValueError:
            continue
        raise AssertionError(f"val_fraction={fraction} must be rejected")


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all tests passed")
