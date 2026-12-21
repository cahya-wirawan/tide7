"""Training objective and blockwise sampler for TIDE-7.

Training loss (three terms, matching the architecture diagram):

1. **Masked-diffusion loss** (MDLM/LLaDA): mask each target token with
   probability ``t``; cross-entropy on masked positions weighted by ``1/t``.
   The model is conditioned on a requested jump size ``dt = t / 2^k`` so it
   learns shortcut-style step-size control.
2. **Shortcut-consistency loss** (optional, stage 2): the student's
   prediction from ``x_t`` must match an EMA teacher's prediction from a
   cleaner state ``x_{t/2}`` at still-masked positions.  This is what makes
   4-8 steps per block viable.
3. **Confidence-calibration loss**: the confidence head learns to predict
   whether the model's own argmax is correct, which the sampler uses for
   adaptive early commitment.

Plus the MoE load-balancing auxiliary loss from the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Tide7


@dataclass
class LossOutput:
    total: torch.Tensor
    diffusion: torch.Tensor
    consistency: torch.Tensor
    calibration: torch.Tensor
    aux: torch.Tensor
    masked_acc: float
    masked_frac: float


def sample_timesteps(batch_size: int, device) -> torch.Tensor:
    """Stratified noise levels: each row draws t from a different slice of
    [0, 1], reducing variance of the 1/t-weighted objective."""
    t = (torch.arange(batch_size, device=device, dtype=torch.float32)
         + torch.rand(batch_size, device=device)) / batch_size
    t = t[torch.randperm(batch_size, device=device)]
    return t.clamp(min=1e-3, max=1.0)


def _prefix_states_with_grad(model: Tide7, context: torch.Tensor):
    """Encode clean context into per-layer states, keeping gradients so the
    context encoder trains end-to-end with the denoiser."""
    B = context.shape[0]
    out = model(
        context,
        t=torch.zeros(B, device=context.device),
        revealed=torch.ones_like(context, dtype=torch.bool),
        confidence=torch.ones_like(context, dtype=torch.float32),
        return_states=True,
        logit_positions=torch.zeros_like(context, dtype=torch.bool),
    )
    return out.states


def diffusion_loss(
    model: Tide7,
    x0: torch.Tensor,
    context_len: int = 0,
    ema_model: Tide7 | None = None,
    consistency_weight: float = 0.0,
    calibration_weight: float = 0.1,
    self_cond_prob: float = 0.0,
    t: torch.Tensor | None = None,
    single_pass: bool = True,
    all_blocks: bool = False,
) -> LossOutput:
    """Compute the full TIDE-7 training loss for a batch of clean sequences.

    ``x0`` is (B, context_len + block_len).  The first ``context_len`` tokens
    are clean context, compressed into recurrent states; diffusion masking
    and loss apply only to the remaining target block — exactly matching
    blockwise generation.  With ``context_len=0`` the whole sequence is the
    diffusion canvas (infilling-style training).

    With ``single_pass`` (and a model that accepts ``context``), context and
    block go through each layer together instead of encoding the context
    first: the same loss and gradients, with half as many layer calls.  The
    consistency loss needs the context states for its teacher, so it keeps
    the two passes.

    With ``all_blocks``, every block of ``x0`` is a target (``context_len``
    is ignored), each conditioned on the clean text before it: one clean pass
    (:meth:`Tide7.block_states`) gives the state coming into every block, and
    the blocks are then denoised as rows of their own, with their own noise
    levels (``t`` is then one per block).  Each block gets exactly the loss it
    would get as the target after ``context_len`` = its start, so a sequence
    of n blocks gives n targets for about twice the work of one.  Needs a
    model with block-local context and without positions.
    """
    device = x0.device
    B = x0.shape[0]
    prefix_states = None
    if all_blocks:
        prefix_states = model.block_states(x0)
        x0 = x0.reshape(-1, model.config.block_size)
        B, context_len = x0.shape[0], 0
    single_pass = (single_pass and context_len > 0
                   and getattr(model, "accepts_context", False)
                   and not (consistency_weight > 0 and ema_model is not None))
    context = None
    if context_len > 0:
        context, target = x0[:, :context_len], x0[:, context_len:]
        if not single_pass:
            prefix_states = _prefix_states_with_grad(model, context)
            context = None
    else:
        target = x0
    L = target.shape[1]

    if t is None:
        t = sample_timesteps(B, device)
    # Shortcut conditioning: requested jump dt = t / 2^k, k in {0,1,2,3}.
    k = torch.randint(0, 4, (B,), device=device)
    dt = t / (2.0 ** k.float())

    masked = torch.rand(B, L, device=device) < t[:, None]
    # Guarantee at least one supervised position per row.
    empty = ~masked.any(dim=1)
    if empty.any():
        rows = empty.nonzero(as_tuple=True)[0]
        masked[rows, torch.randint(L, (len(rows),), device=device)] = True
    revealed = ~masked
    confidence = revealed.float()
    x_t = torch.where(masked, torch.full_like(target, model.mask_id), target)

    def run(mdl, x_in, t_in, dt_in, revealed_in, conf_in, positions,
            self_cond_ids=None, self_cond_conf=None):
        where = (dict(context=context) if single_pass
                 else dict(prefix_states=prefix_states, position_offset=context_len))
        return mdl(
            x_in, t=t_in, dt=dt_in, revealed=revealed_in, confidence=conf_in,
            logit_positions=positions,
            self_cond_ids=self_cond_ids, self_cond_conf=self_cond_conf, **where,
        )

    # Optional self-conditioning: a no-grad first pass predicts the masked
    # tokens; the real pass sees those predictions, confidence-gated.
    self_cond_ids = self_cond_conf = None
    if self_cond_prob > 0 and torch.rand(()) < self_cond_prob:
        with torch.no_grad():
            first = run(model, x_t, t, dt, revealed, confidence, masked)
            probs = F.softmax(first.logits.float(), dim=-1)
            pred_conf, pred_ids = probs.max(dim=-1)
            self_cond_ids = target.clone()
            self_cond_conf = torch.ones(B, L, device=device)
            self_cond_ids[masked] = pred_ids
            self_cond_conf[masked] = pred_conf

    out = run(model, x_t, t, dt, revealed, confidence, masked,
              self_cond_ids, self_cond_conf)

    # 1) Masked-diffusion loss, logits computed only at masked positions.
    ce = F.cross_entropy(out.logits.float(), target[masked], reduction="none")
    # Per-row: (1/t) * sum over masked / L, then mean over rows.
    row_index = masked.nonzero(as_tuple=True)[0]
    per_row = torch.zeros(B, device=device).index_add(0, row_index, ce) / L / t
    diffusion = per_row.mean()
    with torch.no_grad():
        masked_acc = (out.logits.argmax(-1) == target[masked]).float().mean().item()

    # 2) Confidence calibration: predict P(argmax is correct) at masked spots.
    calibration = x0.new_zeros((), dtype=torch.float32)
    if calibration_weight > 0:
        correct = (out.logits.argmax(-1) == target[masked]).float()
        calibration = F.binary_cross_entropy_with_logits(
            out.confidence_logits[masked].float(), correct
        )

    # 3) Shortcut consistency against an EMA teacher at a cleaner state.
    consistency = x0.new_zeros((), dtype=torch.float32)
    if consistency_weight > 0 and ema_model is not None:
        # Reveal roughly half the masked tokens (ground truth) -> x_{t/2}.
        reveal_more = masked & (torch.rand(B, L, device=device) < 0.5)
        still_masked = masked & ~reveal_more
        if still_masked.any():
            x_s = torch.where(reveal_more, target, x_t)
            revealed_s = ~still_masked
            with torch.no_grad():
                teacher = ema_model(
                    x_s, t=t / 2, dt=t / 2, revealed=revealed_s,
                    confidence=revealed_s.float(),
                    prefix_states=[s.detach() for s in prefix_states]
                    if prefix_states else None,
                    logit_positions=still_masked,
                    position_offset=context_len,
                )
                teacher_probs = F.softmax(teacher.logits.float(), dim=-1)
            student = run(model, x_t, t, dt, revealed, confidence, still_masked,
                          self_cond_ids, self_cond_conf)
            consistency = F.kl_div(
                F.log_softmax(student.logits.float(), dim=-1),
                teacher_probs, reduction="batchmean",
            )

    aux = out.aux_loss
    total = (
        diffusion
        + consistency_weight * consistency
        + calibration_weight * calibration
        + model.config.moe_aux_weight * aux
    )
    return LossOutput(
        total=total, diffusion=diffusion, consistency=consistency,
        calibration=calibration, aux=aux, masked_acc=masked_acc,
        masked_frac=masked.float().mean().item(),
    )


class DiffusionLossModule(nn.Module):
    """:func:`diffusion_loss` as a module, so DDP can wrap the whole loss.

    The loss runs the denoiser several times per backward (context encoding,
    self-conditioning, denoising, consistency) and reads attributes such as
    ``mask_id``.  DDP supports neither on a directly wrapped model: it needs
    one forward per backward and hides the attributes.  Wrap this module
    instead, with ``find_unused_parameters=True`` since self-conditioning and
    routed experts may be unused in a given step.
    """

    def __init__(self, model: Tide7):
        super().__init__()
        self.model = model

    def forward(self, x0: torch.Tensor, **kwargs) -> LossOutput:
        return diffusion_loss(self.model, x0, **kwargs)


# --------------------------------------------------------------------------- #
# Blockwise sampler with active-set, confidence-adaptive commitment
# --------------------------------------------------------------------------- #

@torch.no_grad()
def generate(
    model: Tide7,
    prompt_ids: torch.Tensor | list[int],
    max_new_tokens: int = 256,
    steps_per_block: int = 8,
    temperature: float = 0.9,
    top_p: float = 0.95,
    confidence_threshold: float = 0.9,
    eos_id: int | None = None,
    seed: int | None = None,
    context_len: int | None = None,
) -> torch.Tensor:
    """Generate by blockwise masked diffusion.

    Pass ``context_len``, the context length the model was trained with, to
    condition each block exactly as in training: the last ``context_len``
    tokens are re-encoded before every block, the block always sits at
    positions ``[context_len, context_len + block_size)``, and a shorter
    prompt ends at ``context_len``.  Positions then stay inside the trained
    range, however long the output; the position table is never trained
    beyond it.  Older text is dropped, as it is in training.

    Without ``context_len`` (or with 0) the prompt is compressed into
    recurrent states once and each finished block is added to them, so each
    block costs the same however long the text.  With absolute positions,
    prompt plus output must fit in ``max_len`` and positions beyond the
    trained range are untrained.  It matches training exactly only for models
    trained with ``block_local_context`` (the prompt is encoded in segments
    aligned to its end, and each block is one segment); otherwise the
    context's backward direction sees less than in training.

    Committed tokens are passed as fully confident, as revealed tokens are in
    training; the model has never seen revealed tokens with lower confidence.  Each block starts
    as all-[MASK] and is denoised in at most ``steps_per_block`` parallel
    steps: at every step, tokens whose confidence exceeds
    ``confidence_threshold`` commit immediately (easy blocks finish early),
    and at least enough of the most confident tokens commit to guarantee
    completion.  Committed tokens freeze and leave the active set; logits
    are computed only for active positions.  Returns the full sequence
    (prompt + generated) as a 1-D tensor.
    """
    device = next(model.parameters()).device
    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(seed)
    was_training = model.training
    model.eval()

    if isinstance(prompt_ids, list):
        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    else:
        prompt = prompt_ids.to(device).long().flatten()
    if prompt.numel() == 0:
        raise ValueError("prompt_ids must contain at least one token")

    generated: list[int] = []
    block_size = model.config.block_size
    if context_len:
        # Only a position table limits the length.
        if getattr(model, "pos", None) is not None and context_len + block_size > model.config.max_len:
            raise ValueError(f"context_len + block_size exceeds max_len "
                             f"({model.config.max_len})")
        offset = context_len
    else:
        prefix_states = model.encode_states(prompt[None])
        offset = int(prompt.numel())

    while len(generated) < max_new_tokens:
        block_len = min(block_size, max_new_tokens - len(generated))
        if context_len:
            window = torch.cat([prompt, torch.tensor(generated, dtype=torch.long,
                                                     device=device)])[-context_len:]
            prefix_states = model.encode_states(
                window[None], position_offset=context_len - len(window))
        x = torch.full((1, block_len), model.mask_id, dtype=torch.long, device=device)
        committed = torch.zeros(block_len, dtype=torch.bool, device=device)
        self_cond_ids = self_cond_conf = None

        for step in range(steps_per_block):
            active = ~committed
            if not active.any():
                break
            steps_left = steps_per_block - step
            t_now = steps_left / steps_per_block
            dt = 1.0 / steps_per_block
            out = model(
                x,
                t=torch.tensor([t_now], device=device),
                dt=torch.tensor([dt], device=device),
                revealed=committed[None],
                confidence=committed[None].float(),
                prefix_states=prefix_states,
                logit_positions=active[None],
                self_cond_ids=self_cond_ids,
                self_cond_conf=self_cond_conf,
                position_offset=offset,
            )
            logits = out.logits.float()  # (n_active, V)
            if temperature <= 0:
                cand_conf, candidates = F.softmax(logits, dim=-1).max(dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
                    cumulative = sorted_probs.cumsum(dim=-1)
                    keep = cumulative - sorted_probs < top_p
                    sorted_probs = sorted_probs * keep
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
                candidates = torch.multinomial(probs, 1, generator=generator).squeeze(1)
                cand_conf = probs.gather(1, candidates[:, None]).squeeze(1)

            active_idx = active.nonzero(as_tuple=True)[0]
            # Commit everything confident enough, plus enough of the best
            # remaining tokens to guarantee finishing within the step budget.
            min_commit = -(-len(active_idx) // steps_left)  # ceil
            order = cand_conf.argsort(descending=True)
            n_confident = int((cand_conf >= confidence_threshold).sum())
            n_commit = min(len(active_idx), max(min_commit, n_confident))
            commit_local = order[:n_commit]
            commit_pos = active_idx[commit_local]
            x[0, commit_pos] = candidates[commit_local]
            committed[commit_pos] = True

            # Self-conditioning for the next step: current best guesses, with
            # committed tokens at confidence 1 as in training.
            self_cond_ids = x.clone()
            self_cond_conf = committed[None].float()
            remaining_local = order[n_commit:]
            if len(remaining_local):
                rem_pos = active_idx[remaining_local]
                self_cond_ids[0, rem_pos] = candidates[remaining_local]
                self_cond_conf[0, rem_pos] = cand_conf[remaining_local]

        block_ids = x[0]
        if not context_len:
            # Compress the finished block into the recurrent state for the next.
            prefix_states = model.encode_states(
                block_ids[None], prefix_states=prefix_states, position_offset=offset
            )
            offset += block_len
        for token in block_ids.tolist():
            generated.append(int(token))
            if eos_id is not None and token == eos_id:
                if was_training:
                    model.train()
                return torch.cat([prompt, torch.tensor(generated, device=device)])

    if was_training:
        model.train()
    return torch.cat([prompt, torch.tensor(generated, device=device)])
