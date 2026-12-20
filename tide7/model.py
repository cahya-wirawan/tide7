"""TIDE-7 model: bidirectional delta-RWKV denoiser for masked text diffusion.

Key mechanisms (see README for the full design rationale):

* **Bidirectional delta-state time mixing.**  Each layer runs forward and
  backward RWKV-7-style scans.  Per head, a matrix state ``S`` (key -> value)
  is updated by decay, delta-rule erasure, and gated writing:

      S <- S * diag(alpha_t)                      # forget
      S <- S - erase_t * (S a_t) a_t^T            # delta-rule erase
      S <- S + write_t * v_t k_t^T                # write current token
      o_t = S r_t                                 # receptance readout

* **Noise-and-confidence-controlled memory.**  The decay ``alpha`` depends on
  the diffusion noise level ``t`` and per-token uncertainty; the write gate
  is ``revealed * confidence^rho`` (plus a small floor for [MASK]), so
  placeholder tokens barely pollute the state while confident anchors
  broadcast far at high noise.

* **Local/global hierarchy.**  Most layers initialise with short horizons;
  every ``global_every``-th layer with long horizons.

* **Sparse channel mixing** (shared expert + top-1 routed experts) and a
  **factorised vocabulary head** that is evaluated only at requested
  (masked/active) positions.

Scan implementations (``config.scan_mode``): ``"chunked"`` (default) is an
exact chunk-parallel reformulation — sequential only across chunks, with
all intra-chunk interactions computed as batched matmuls plus one triangular
solve; ``"sequential"`` is the reference per-token loop; ``"triton"`` is an
experimental fused CUDA kernel (see ``tide7/triton_scan.py``).  All three
compute identical maths and are cross-checked in the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Tide7Config


# --------------------------------------------------------------------------- #
# Small building blocks
# --------------------------------------------------------------------------- #

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def neighbour_mix(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Dual token shift: interpolate each position with both neighbours.

    ``mu``: (P, D) learned mixes for P projections.  Returns (P, B, L, D).
    """
    if x.shape[1] == 1:
        neighbours = x
    else:
        prev = F.pad(x[:, :-1], (0, 0, 1, 0), mode="replicate")
        nxt = F.pad(x[:, 1:], (0, 0, 0, 1), mode="replicate")
        neighbours = 0.5 * (prev + nxt)
    mu = torch.sigmoid(mu)
    return mu[:, None, None] * x[None] + (1.0 - mu[:, None, None]) * neighbours[None]


class TimeEmbedding(nn.Module):
    """Embeds noise level ``t`` and requested jump size ``dt`` (shortcut
    conditioning: the model knows how large a denoising step it must make)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model * 4), nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def _sinusoidal(self, values: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=values.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = values.float()[:, None] * 1000.0 * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return emb

    def forward(self, t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self._sinusoidal(t), self._sinusoidal(dt)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


# --------------------------------------------------------------------------- #
# Delta-state scan
# --------------------------------------------------------------------------- #

# Largest per-token decay exponent.  Bounds the chunked scan's rescale factors
# to exp(32 / 2 * 5) = e^80, inside float32 range (see delta_scan_chunked).
MAX_DECAY = 5.0


def delta_scan(
    k: torch.Tensor,       # (B, L, H, Dh) L2-normalised keys
    v: torch.Tensor,       # (B, L, H, Dh) values
    r: torch.Tensor,       # (B, L, H, Dh) receptance readout vectors
    a: torch.Tensor,       # (B, L, H, Dh) L2-normalised erase vectors
    alpha: torch.Tensor,   # (B, L, H, Dh) decay in (0, 1), per key channel
    write: torch.Tensor,   # (B, L, H) write gate in [0, 1]
    erase: torch.Tensor,   # (B, L, H) erase gate in [0, 1]
    init_state: torch.Tensor | None = None,  # (B, H, Dh, Dh)
) -> tuple[torch.Tensor, torch.Tensor]:
    """One directional delta-RWKV scan.  Returns (outputs, final_state)."""
    B, L, H, Dh = k.shape
    if init_state is None:
        state = k.new_zeros(B, H, Dh, Dh)
    else:
        state = init_state
    outs = []
    for t in range(L):
        # Forget: decay each key channel of the state.
        state = state * alpha[:, t][:, :, None, :]
        # Delta-rule erase along direction a_t.
        state_a = torch.einsum("bhvk,bhk->bhv", state, a[:, t])
        state = state - erase[:, t][:, :, None, None] * state_a[:, :, :, None] * a[:, t][:, :, None, :]
        # Write the current token (gated by revealed/confidence upstream).
        state = state + write[:, t][:, :, None, None] * v[:, t][:, :, :, None] * k[:, t][:, :, None, :]
        # Receptance readout (includes the current token).
        outs.append(torch.einsum("bhvk,bhk->bhv", state, r[:, t]))
    return torch.stack(outs, dim=1), state


def delta_scan_chunked(
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    a: torch.Tensor,
    alpha: torch.Tensor,
    write: torch.Tensor,
    erase: torch.Tensor,
    init_state: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-parallel delta-RWKV scan, mathematically identical to
    :func:`delta_scan` but sequential only across chunks.

    Derivation (per chunk, indices local, ``S0`` = incoming state,
    ``G_t = prod_{s<=t} alpha_s`` chunk-local cumulative decay): define the
    erase readouts ``Y_t = S_{t-1} diag(alpha_t) a_t``.  Unrolling the
    recurrence gives, for ``j < t``,

        Y_t = S0 (G_t * a_t)
              + sum_j [ -erase_j Y_j (a_j . (G_t/G_j * a_t))
                        + write_j v_j (k_j . (G_t/G_j * a_t)) ]

    which is a lower-triangular linear system for ``Y`` (solved with
    ``solve_triangular``).  Outputs and the final state then follow by the
    same unrolling with ``r_t`` in place of ``a_t``.  All decay ratios
    ``G_t/G_j <= 1``, so the formulation is stable; interaction matrices are
    computed as matmuls of decay-rescaled vectors (rescaled around the
    chunk midpoint to bound magnitudes).  The rescale factors span at most
    half a chunk, so float32 (overflow near e^88) needs
    ``chunk_size / 2 * max_decay < 88``: hence the chunk-size cap of 32
    together with ``MAX_DECAY = 5``, i.e. ``alpha >= exp(-5)``.

    Complexity per chunk: O(C^2 * Dh) matmul work with O(1) sequential
    depth, versus O(C * Dh^2) work with O(C) depth for the reference loop.
    Internals run in float32 when inputs are half precision.
    """
    if not 1 <= chunk_size <= 32:
        raise ValueError("chunk_size must be in [1, 32] for numerical stability")
    B, L, H, Dh = k.shape
    in_dtype = k.dtype
    work_dtype = torch.float32 if in_dtype in (torch.float16, torch.bfloat16) else in_dtype

    def bh(x: torch.Tensor) -> torch.Tensor:  # (B,L,H,Dh) -> (B*H,L,Dh)
        return x.permute(0, 2, 1, 3).reshape(B * H, L, Dh).to(work_dtype)

    k_, v_, r_, a_, alpha_ = bh(k), bh(v), bh(r), bh(a), bh(alpha)
    write_ = write.permute(0, 2, 1).reshape(B * H, L).to(work_dtype)
    erase_ = erase.permute(0, 2, 1).reshape(B * H, L).to(work_dtype)
    if init_state is None:
        state = k.new_zeros(B * H, Dh, Dh, dtype=work_dtype)
    else:
        state = init_state.reshape(B * H, Dh, Dh).to(work_dtype)

    outs = []
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        C = end - start
        kc, vc, rc, ac = k_[:, start:end], v_[:, start:end], r_[:, start:end], a_[:, start:end]
        wc, ec = write_[:, start:end], erase_[:, start:end]
        log_g = torch.cumsum(torch.log(alpha_[:, start:end].clamp_min(1e-6)), dim=1)
        g = torch.exp(log_g)
        # Interaction matrices inter[t, j] = sum_c left[t, c] * right[j, c]
        # with decay ratio G_t/G_j folded in via midpoint rescaling.
        ref = log_g[:, C // 2:C // 2 + 1, :]
        left = torch.stack([ac * torch.exp(log_g - ref),
                            rc * torch.exp(log_g - ref)])          # (2, BH, C, Dh)
        right = torch.stack([ac * torch.exp(ref - log_g),
                             kc * torch.exp(ref - log_g)])         # (2, BH, C, Dh)
        inter = torch.einsum("pbtd,qbjd->pqbtj", left, right)
        # Entries with j > t hold growing ratios that can overflow to inf, so
        # drop them with tril; multiplying by a 0/1 mask would give inf * 0 = nan.
        aa, ka = inter[0].tril(-1)                                 # j < t
        ar, kr = inter[1].tril()                                   # j <= t

        # Solve (I + L) Y = RHS for the erase readouts Y.
        rhs = torch.einsum("bvk,btk->btv", state, g * ac)
        rhs = rhs + torch.matmul(ka * wc[:, None, :], vc)
        system = (torch.eye(C, device=k.device, dtype=work_dtype)[None]
                  + aa * ec[:, None, :])
        y = torch.linalg.solve_triangular(system, rhs, upper=False)

        out = torch.einsum("bvk,btk->btv", state, g * rc)
        out = out - torch.matmul(ar * ec[:, None, :], y)
        out = out + torch.matmul(kr * wc[:, None, :], vc)
        outs.append(out)

        # Final state: decay S0 and every rank-1 update to the chunk end.
        last_ratio = torch.exp(log_g[:, -1:, :] - log_g)           # G_last/G_j
        state = state * g[:, -1][:, None, :]
        state = state + torch.einsum("bjv,bjc->bvc", -ec[:, :, None] * y,
                                     ac * last_ratio)
        state = state + torch.einsum("bjv,bjc->bvc", wc[:, :, None] * vc,
                                     kc * last_ratio)

    out = torch.cat(outs, dim=1).reshape(B, H, L, Dh).permute(0, 2, 1, 3)
    return out.to(in_dtype), state.reshape(B, H, Dh, Dh).to(in_dtype)


def run_delta_scan(
    config: Tide7Config,
    k: torch.Tensor, v: torch.Tensor, r: torch.Tensor, a: torch.Tensor,
    alpha: torch.Tensor, write: torch.Tensor, erase: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to the scan implementation selected by ``config.scan_mode``."""
    if config.scan_mode == "sequential":
        return delta_scan(k, v, r, a, alpha, write, erase, init_state)
    if config.scan_mode == "triton":
        from .triton_scan import delta_scan_triton

        return delta_scan_triton(k, v, r, a, alpha, write, erase, init_state,
                                 chunk_size=config.chunk_size)
    return delta_scan_chunked(k, v, r, a, alpha, write, erase, init_state,
                              chunk_size=config.chunk_size)


# --------------------------------------------------------------------------- #
# Time mixing
# --------------------------------------------------------------------------- #

class BiDeltaTimeMix(nn.Module):
    """Bidirectional, noise-and-confidence-controlled delta-RWKV time mixing."""

    def __init__(self, config: Tide7Config, is_global: bool):
        super().__init__()
        self.config = config
        d, h, dh = config.d_model, config.n_head, config.head_dim
        self.mu = nn.Parameter(torch.zeros(4, d))  # token-shift mixes: r, k, v, a
        self.Wr = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wa = nn.Linear(d, d, bias=False)      # erase vectors
        self.Wgate = nn.Linear(d, d, bias=False)   # forward/backward fusion
        self.Wo = nn.Linear(d, d, bias=False)
        self.Werase = nn.Linear(d, h, bias=False)  # per-head erase gate
        self.Wwrite = nn.Linear(d, h, bias=False)  # per-head write modulation
        # Low-rank data-dependent decay (RWKV-7 style), zero-init output.
        self.Wdecay1 = nn.Linear(d, config.decay_rank, bias=False)
        self.Wdecay2 = nn.Linear(config.decay_rank, d, bias=False)
        nn.init.zeros_(self.Wdecay2.weight)

        base = config.global_decay_init if is_global else config.local_decay_init
        spread = torch.linspace(-0.5, 0.5, dh)
        self.decay_base = nn.Parameter(base + spread[None].repeat(h, 1))
        # Noise-adaptive decay strength (learnable; may flip sign per channel).
        self.beta = nn.Parameter(torch.full((h, dh), config.nad_init))
        # Uncertainty-adaptive decay: uncertain tokens decay faster.
        self.eta = nn.Parameter(torch.full((h, dh), 0.5))

    def decay_alpha(
        self, x: torch.Tensor, t: torch.Tensor, uncertainty: torch.Tensor
    ) -> torch.Tensor:
        """Per-token decay alpha (B, L, H, Dh) in (0, 1).

        decay = softplus(base - beta*(t-1/2) + eta*uncertainty + lowrank(x))
        High noise -> smaller decay -> longer horizon.  Uncertain tokens ->
        larger decay -> shorter horizon.
        """
        B, L, _ = x.shape
        cfg = self.config
        lowrank = self.Wdecay2(torch.tanh(self.Wdecay1(x))).view(B, L, cfg.n_head, cfg.head_dim)
        decay = (
            self.decay_base[None, None]
            - self.beta[None, None] * (t.float() - 0.5)[:, None, None, None]
            + self.eta[None, None] * uncertainty[:, :, None, None]
            + lowrank
        )
        return torch.exp(-F.softplus(decay).clamp(max=MAX_DECAY))

    def forward(
        self,
        x: torch.Tensor,             # (B, L, D)
        t: torch.Tensor,             # (B,) noise level
        write_gate: torch.Tensor,    # (B, L) in [0, 1]
        uncertainty: torch.Tensor,   # (B, L) in [0, 1]
        prefix_state: torch.Tensor | None = None,
        suffix_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        B, L, _ = x.shape
        H, Dh = cfg.n_head, cfg.head_dim
        xr, xk, xv, xa = neighbour_mix(x, self.mu)

        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.view(B, L, H, Dh)

        r = torch.sigmoid(self.Wr(xr))
        k = F.normalize(heads(self.Wk(xk)), dim=-1)
        v = heads(self.Wv(xv))
        a = F.normalize(heads(self.Wa(xa)), dim=-1)
        r_heads = heads(r)
        alpha = self.decay_alpha(x, t, uncertainty)
        erase = torch.sigmoid(self.Werase(xr))                       # (B, L, H)
        write = write_gate[:, :, None] * torch.sigmoid(self.Wwrite(xr))

        # Both directions run as one scan over a doubled batch: same maths, but
        # about 40% fewer GPU operations, whose launch cost limits small batches.
        init_state = None
        if prefix_state is not None or suffix_state is not None:
            given = prefix_state if prefix_state is not None else suffix_state
            empty = torch.zeros_like(given)
            init_state = torch.cat([
                prefix_state if prefix_state is not None else empty,
                suffix_state if suffix_state is not None else empty,
            ])
        out, final_states = run_delta_scan(
            cfg, *(torch.cat([y, y.flip(1)])
                   for y in (k, v, r_heads, a, alpha, write, erase)), init_state)
        fwd, bwd = out[:B], out[B:].flip(1)
        final_state = final_states[:B]

        gate = torch.sigmoid(self.Wgate(xr)).view(B, L, H, Dh)
        fused = (gate * fwd + (1.0 - gate) * bwd).reshape(B, L, cfg.d_model)
        return self.Wo(fused), final_state


# --------------------------------------------------------------------------- #
# Channel mixing (shared expert + top-1 routed experts)
# --------------------------------------------------------------------------- #

class _Expert(nn.Module):
    """Squared-ReLU MLP (RWKV channel-mixing shape), optionally gated.

    The shared expert is always gated.  Routed experts are not by default,
    since the router probability already scales their output.
    """

    def __init__(self, d: int, d_ff: int, gated: bool = True):
        super().__init__()
        self.Wk = nn.Linear(d, d_ff, bias=False)
        self.Wv = nn.Linear(d_ff, d, bias=False)
        self.Wr = nn.Linear(d, d, bias=False) if gated else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.Wv(torch.relu(self.Wk(x)) ** 2)
        return out if self.Wr is None else torch.sigmoid(self.Wr(x)) * out


class ChannelMixMoE(nn.Module):
    def __init__(self, config: Tide7Config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.mu = nn.Parameter(torch.zeros(2, d))
        self.shared = _Expert(d, config.d_ff)
        self.experts = nn.ModuleList(
            _Expert(d, config.expert_d_ff, gated=config.expert_gated)
            for _ in range(config.num_experts)
        )
        self.router = nn.Linear(d, config.num_experts, bias=False) if config.num_experts else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xr, xk = neighbour_mix(x, self.mu)
        # Shared expert sees the token-shifted input (classic RWKV channel mix).
        out = torch.sigmoid(self.shared.Wr(xr)) * self.shared.Wv(
            torch.relu(self.shared.Wk(xk)) ** 2
        )
        aux = x.new_zeros(())
        if self.router is not None:
            B, L, D = x.shape
            flat = x.reshape(B * L, D)
            router_logits = self.router(flat)
            router_probs = F.softmax(router_logits.float(), dim=-1)
            top_prob, top_idx = router_probs.max(dim=-1)
            routed = torch.zeros_like(flat)
            for expert_idx, expert in enumerate(self.experts):
                selected = top_idx == expert_idx
                if selected.any():
                    # Under autocast the expert output is half precision.
                    routed[selected] = expert(flat[selected]).to(routed.dtype)
            out = out + (routed * top_prob[:, None].to(flat.dtype)).view(B, L, D)
            # Switch-style load-balancing loss.
            fraction = F.one_hot(top_idx, self.config.num_experts).float().mean(0)
            aux = self.config.num_experts * (fraction * router_probs.mean(0)).sum()
        return out, aux


# --------------------------------------------------------------------------- #
# Block and model
# --------------------------------------------------------------------------- #

class TideBlock(nn.Module):
    def __init__(self, config: Tide7Config, layer_idx: int):
        super().__init__()
        d = config.d_model
        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.time_mix = BiDeltaTimeMix(config, is_global=config.is_global_layer(layer_idx))
        self.channel_mix = ChannelMixMoE(config)
        # FiLM conditioning from the (t, dt) embedding; zero-init.
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x, t, t_emb, write_gate, uncertainty,
                prefix_state=None, suffix_state=None):
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = self.ln1(x) * (1.0 + scale[:, None]) + shift[:, None]
        mixed, final_state = self.time_mix(
            h, t, write_gate, uncertainty, prefix_state, suffix_state
        )
        x = x + self.drop(mixed)
        channel_out, aux = self.channel_mix(self.ln2(x))
        x = x + self.drop(channel_out)
        return x, final_state, aux


@dataclass
class ModelOutput:
    logits: torch.Tensor                 # (B, L, V) or (N_selected, V)
    confidence_logits: torch.Tensor      # (B, L)
    aux_loss: torch.Tensor               # MoE load-balancing loss (scalar)
    hidden: torch.Tensor                 # (B, L, D) final hidden states
    states: list[torch.Tensor] | None = None  # per-layer forward states


class Tide7(nn.Module):
    """Masked-diffusion denoiser: predicts clean tokens p(x0 | x_t, t, dt)."""

    def __init__(self, config: Tide7Config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.emb = nn.Embedding(config.vocab_size + 1, d)  # last row = [MASK]
        self.pos = nn.Embedding(config.max_len, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        # Self-conditioning: previous step's predicted tokens, confidence-gated.
        self.self_cond_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.self_cond_proj.weight)
        self.time_emb = TimeEmbedding(d)
        self.blocks = nn.ModuleList(
            TideBlock(config, i) for i in range(config.n_layer)
        )
        self.ln_out = RMSNorm(d)
        self.drop = nn.Dropout(config.dropout)
        # Factorised vocabulary head.
        self.head_down = nn.Linear(d, config.head_rank, bias=False)
        self.head_up = nn.Linear(config.head_rank, config.vocab_size, bias=False)
        nn.init.normal_(self.head_up.weight, std=0.02)
        # Confidence head: predicts P(prediction at this position is correct).
        self.confidence_head = nn.Sequential(
            nn.Linear(d, max(32, d // 4)), nn.SiLU(), nn.Linear(max(32, d // 4), 1)
        )
        nn.init.zeros_(self.confidence_head[-1].weight)
        nn.init.zeros_(self.confidence_head[-1].bias)

    @property
    def mask_id(self) -> int:
        return self.config.mask_id

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def compute_logits(
        self, hidden: torch.Tensor, positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Vocabulary logits for all positions, or only where ``positions``
        (bool, (B, L)) is True — returned flattened as (N_selected, V)."""
        if positions is not None:
            hidden = hidden[positions]
        return self.head_up(self.head_down(hidden))

    def forward(
        self,
        x_t: torch.Tensor,                        # (B, L) ids, mask_id = masked
        t: torch.Tensor,                          # (B,) noise level in [0, 1]
        dt: torch.Tensor | None = None,           # (B,) requested jump size
        revealed: torch.Tensor | None = None,     # (B, L) bool
        confidence: torch.Tensor | None = None,   # (B, L) in [0, 1]
        prefix_states: list[torch.Tensor] | None = None,
        suffix_states: list[torch.Tensor] | None = None,
        return_states: bool = False,
        logit_positions: torch.Tensor | None = None,
        self_cond_ids: torch.Tensor | None = None,
        self_cond_conf: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> ModelOutput:
        cfg = self.config
        B, L = x_t.shape
        if position_offset + L > cfg.max_len:
            raise ValueError(
                f"position_offset + length ({position_offset + L}) exceeds "
                f"max_len ({cfg.max_len})"
            )
        if dt is None:
            dt = t
        if revealed is None:
            revealed = x_t != cfg.mask_id
        if confidence is None:
            confidence = revealed.float()
        confidence = confidence.clamp(0.0, 1.0)
        # Novel core: write gate and uncertainty derived from revealed/confidence.
        write_gate = torch.where(
            revealed,
            confidence.pow(cfg.confidence_power),
            torch.full_like(confidence, cfg.mask_write_floor),
        )
        uncertainty = 1.0 - confidence

        positions = torch.arange(position_offset, position_offset + L, device=x_t.device)
        h = self.emb(x_t) + self.pos(positions)[None]
        if self_cond_ids is not None:
            conf = self_cond_conf if self_cond_conf is not None else torch.ones_like(confidence)
            h = h + self.self_cond_proj(self.emb(self_cond_ids)) * conf[:, :, None]
        h = self.drop(h)

        t_emb = self.time_emb(t, dt)
        aux_total = h.new_zeros(())
        states: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            h, final_state, aux = block(
                h, t, t_emb, write_gate, uncertainty,
                prefix_state=prefix_states[i] if prefix_states else None,
                suffix_state=suffix_states[i] if suffix_states else None,
            )
            aux_total = aux_total + aux
            if return_states:
                states.append(final_state)
        h = self.ln_out(h)
        return ModelOutput(
            logits=self.compute_logits(h, logit_positions),
            confidence_logits=self.confidence_head(h).squeeze(-1),
            aux_loss=aux_total / max(1, cfg.n_layer),
            hidden=h,
            states=states if return_states else None,
        )

    @torch.no_grad()
    def encode_states(
        self,
        x: torch.Tensor,
        prefix_states: list[torch.Tensor] | None = None,
        position_offset: int = 0,
    ) -> list[torch.Tensor]:
        """Compress clean context tokens into per-layer forward states.

        Used between blocks during generation: the returned states condition
        the next block exactly as a cached KV/state would in an AR model.
        """
        was_training = self.training
        self.eval()
        B = x.shape[0]
        out = self.forward(
            x,
            t=torch.zeros(B, device=x.device),
            revealed=torch.ones_like(x, dtype=torch.bool),
            confidence=torch.ones_like(x, dtype=torch.float32),
            prefix_states=prefix_states,
            return_states=True,
            logit_positions=torch.zeros_like(x, dtype=torch.bool),
            position_offset=position_offset,
        )
        if was_training:
            self.train()
        assert out.states is not None
        return out.states
