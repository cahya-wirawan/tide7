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


def segment_ends(length: int, bounds: tuple[int, ...], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Bool masks (length,) of the first and last position of each segment,
    for segments starting at 0 and at each of ``bounds``."""
    pos = torch.arange(length, device=device)
    starts = torch.tensor((0, *bounds), device=device)
    first = (pos[:, None] == starts).any(1)
    last = (pos[:, None] == torch.tensor((*bounds, length), device=device) - 1).any(1)
    return first, last


def neighbour_mix(x: torch.Tensor, mu: torch.Tensor,
                  segments: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Dual token shift: interpolate each position with both neighbours.

    ``mu``: (P, D) learned mixes for P projections.  Returns (P, B, L, D).
    With ``segments`` (masks from :func:`segment_ends`), the sequence is
    split into segments that do not see each other; each segment's ends
    repeat themselves, as the sequence's ends do.
    """
    if x.shape[1] == 1:
        neighbours = x
    else:
        # cat rather than F.pad: torch.compile can fuse it.
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        nxt = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
        if segments is not None:
            first, last = segments
            prev = torch.where(first[None, :, None], x, prev)
            nxt = torch.where(last[None, :, None], x, nxt)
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


def reset_positions(reset_at: int | tuple[int, ...] | None, length: int) -> tuple[int, ...]:
    """``reset_at`` (one position or several) as a sorted tuple inside [0, length)."""
    if reset_at is None:
        return ()
    positions = (reset_at,) if isinstance(reset_at, int) else reset_at
    return tuple(sorted(p for p in set(positions) if 0 <= p < length))


def row_mask(rows: torch.Tensor | slice, n: int, device) -> torch.Tensor:
    """``reset_rows`` (a bool tensor, or a slice of the n rows) as a bool tensor."""
    if isinstance(rows, slice):
        mask = torch.zeros(n, dtype=torch.bool, device=device)
        mask[rows] = True
        return mask
    return rows


def delta_scan(
    k: torch.Tensor,       # (B, L, H, Dh) L2-normalised keys
    v: torch.Tensor,       # (B, L, H, Dh) values
    r: torch.Tensor,       # (B, L, H, Dh) receptance readout vectors
    a: torch.Tensor,       # (B, L, H, Dh) L2-normalised erase vectors
    alpha: torch.Tensor,   # (B, L, H, Dh) decay in (0, 1), per key channel
    write: torch.Tensor,   # (B, L, H) write gate in [0, 1]
    erase: torch.Tensor,   # (B, L, H) erase gate in [0, 1]
    init_state: torch.Tensor | None = None,  # (B, H, Dh, Dh)
    reset_at: int | tuple[int, ...] | None = None,
    reset_rows: torch.Tensor | slice | None = None,  # (B,) bool, or a slice
) -> tuple[torch.Tensor, torch.Tensor]:
    """One directional delta-RWKV scan.  Returns (outputs, final_state).

    With ``reset_at`` (a position or several), the rows selected by
    ``reset_rows`` drop their state just before each of those positions and
    start again from zero.
    """
    B, L, H, Dh = k.shape
    if init_state is None:
        state = k.new_zeros(B, H, Dh, Dh)
    else:
        state = init_state
    resets = reset_positions(reset_at, L)
    outs = []
    for t in range(L):
        if t in resets:
            state = state * (~row_mask(reset_rows, B, k.device)).to(state.dtype)[:, None, None, None]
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
    reset_at: int | tuple[int, ...] | None = None,
    reset_rows: torch.Tensor | slice | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-parallel delta-RWKV scan, mathematically identical to
    :func:`delta_scan` but sequential only across chunks.  Chunk boundaries
    are placed at each ``reset_at``, where the state is reset between chunks.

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

    # One stacked tensor per step instead of separate ones: with short blocks
    # the time goes into launching GPU operations, not into the arithmetic.
    def heads_first(*xs: torch.Tensor) -> torch.Tensor:  # -> (len(xs), B*H, L, ...)
        x = torch.stack([x.to(work_dtype) for x in xs]).transpose(2, 3)
        return x.reshape(len(xs), B * H, L, *x.shape[4:])

    k_, v_, r_, a_, alpha_ = heads_first(k, v, r, a, alpha).unbind(0)
    write_, erase_ = heads_first(write, erase).unbind(0)
    log_alpha = torch.log(alpha_.clamp_min(1e-6))
    queries = torch.cat([a_, r_], dim=-1).view(B * H, L, 2, Dh)
    keys = torch.cat([a_, k_], dim=-1).view(B * H, L, 2, Dh)
    if init_state is None:
        state = k.new_zeros(B * H, Dh, Dh, dtype=work_dtype)
    else:
        state = init_state.reshape(B * H, Dh, Dh).to(work_dtype)

    resets = reset_positions(reset_at, L)
    edges = sorted({0, *resets, L})
    starts = [s for a, b in zip(edges, edges[1:]) for s in range(a, b, chunk_size)]
    if resets:
        keep = (~row_mask(reset_rows, B, k.device))[:, None].expand(B, H)
        keep = keep.reshape(B * H, 1, 1).to(work_dtype)

    outs = []
    for start, end in zip(starts, starts[1:] + [L]):
        C = end - start
        if start in resets:
            state = state * keep
        # Row order: all erase vectors, then all readouts (or writes).
        q = queries[:, start:end].transpose(1, 2)                  # (BH, 2, C, Dh)
        p = keys[:, start:end].transpose(1, 2)
        wc, ec = write_[:, start:end, None], erase_[:, start:end, None]
        wv = wc * v_[:, start:end]
        log_g = torch.cumsum(log_alpha[:, start:end], dim=1)
        # inter[t, j] = sum_c q[t, c] * p[j, c] * G_t[c] / G_j[c], with the
        # decay ratio folded in via midpoint rescaling.
        rel = (log_g - log_g[:, C // 2:C // 2 + 1])[:, None]
        left = (q * torch.exp(rel)).reshape(B * H, 2 * C, Dh)
        right = (p * torch.exp(-rel)).reshape(B * H, 2 * C, Dh)
        inter = torch.matmul(left, right.transpose(1, 2)).view(B * H, 2, C, 2, C)
        # Entries with j > t hold growing ratios that can overflow to inf, so
        # drop them with tril; multiplying by a 0/1 mask would give inf * 0 = nan.
        erase_rows = inter[:, 0].transpose(1, 2).tril(-1)          # j < t
        read_rows = inter[:, 1].transpose(1, 2).tril()             # j <= t
        aa, ka = erase_rows.unbind(1)
        ar, kr = read_rows.unbind(1)
        # What the incoming state alone contributes to each erase and readout.
        from_state = torch.matmul(
            (q * torch.exp(log_g)[:, None]).reshape(B * H, 2 * C, Dh),
            state.transpose(1, 2))

        # Solve (I + L) Y = RHS for the erase readouts Y.  The diagonal of
        # ``aa`` is zero, so unitriangular=True supplies the identity.
        y = torch.linalg.solve_triangular(
            aa * ec.transpose(1, 2), from_state[:, :C] + torch.matmul(ka, wv),
            upper=False, unitriangular=True)

        # Each token adds two rank-1 terms to the state: -erase*y a^T + write*v k^T.
        updates = torch.cat([-ec * y, wv], dim=1)                  # (BH, 2C, Dh)
        outs.append(from_state[:, C:]
                    + torch.matmul(torch.cat([ar, kr], dim=-1), updates))

        # Final state: decay S0 and every rank-1 update to the chunk end.
        last = log_g[:, -1:]
        decayed = (p * torch.exp(last - log_g)[:, None]).reshape(B * H, 2 * C, Dh)
        state = state * torch.exp(last) + torch.matmul(updates.transpose(1, 2), decayed)

    out = torch.cat(outs, dim=1).reshape(B, H, L, Dh).transpose(1, 2)
    return out.to(in_dtype), state.reshape(B, H, Dh, Dh).to(in_dtype)


def run_delta_scan(
    config: Tide7Config,
    k: torch.Tensor, v: torch.Tensor, r: torch.Tensor, a: torch.Tensor,
    alpha: torch.Tensor, write: torch.Tensor, erase: torch.Tensor,
    init_state: torch.Tensor | None = None,
    reset_at: int | tuple[int, ...] | None = None,
    reset_rows: torch.Tensor | slice | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to the scan implementation selected by ``config.scan_mode``.

    Autocast is off inside: it would run the scan's matmuls in half precision
    whatever the inputs' dtype.
    """
    args = (k, v, r, a, alpha, write, erase, init_state)
    reset = dict(reset_at=reset_at, reset_rows=reset_rows)
    with torch.autocast(device_type=k.device.type, enabled=False):
        if config.scan_mode == "sequential":
            return delta_scan(*args, **reset)
        if config.scan_mode == "triton":
            from .triton_scan import delta_scan_triton

            return delta_scan_triton(*args, chunk_size=config.chunk_size, **reset)
        if config.scan_mode == "fla":
            from .fla_scan import delta_scan_fla

            return delta_scan_fla(*args, **reset)
        return delta_scan_chunked(*args, chunk_size=config.chunk_size, **reset)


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
        """Per-token decay alpha (B, L, H, Dh) in (0, 1); ``t`` is (B,) or (B, L).

        decay = softplus(base - beta*(t-1/2) + eta*uncertainty + lowrank(x))
        High noise -> smaller decay -> longer horizon.  Uncertain tokens ->
        larger decay -> shorter horizon.
        """
        B, L, _ = x.shape
        cfg = self.config
        lowrank = self.Wdecay2(torch.tanh(self.Wdecay1(x))).view(B, L, cfg.n_head, cfg.head_dim)
        t = t.float() if t.dim() == 2 else t.float()[:, None]
        decay = (
            self.decay_base[None, None]
            - self.beta[None, None] * (t - 0.5)[:, :, None, None]
            + self.eta[None, None] * uncertainty[:, :, None, None]
            + lowrank
        )
        return torch.exp(-F.softplus(decay).clamp(max=MAX_DECAY))

    def forward(
        self,
        x: torch.Tensor,             # (B, L, D)
        t: torch.Tensor,             # (B,) noise level, or (B, L) per token
        write_gate: torch.Tensor,    # (B, L) in [0, 1]
        uncertainty: torch.Tensor,   # (B, L) in [0, 1]
        prefix_state: torch.Tensor | None = None,
        suffix_state: torch.Tensor | None = None,
        bounds: tuple[int, ...] = (),
        segments: tuple[torch.Tensor, torch.Tensor] | None = None,
        chain: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``bounds`` split the sequence into segments (masks in ``segments``):
        the forward direction runs through all of them, while the backward
        direction and the token shift stay inside each one.  Clean context
        followed by a block is split at least where the block starts, so the
        block is read by the context's forward state but never read back.

        With ``chain`` = n, the rows are n consecutive segments of each
        sequence, (B / n sequences) * n: everything stays inside a row except
        the forward state, which runs from each row into the next, as if the
        sequence were one row split by ``bounds`` (see :meth:`_chained`).  The
        returned state is then each row's incoming forward state."""
        cfg = self.config
        B, L, _ = x.shape
        H, Dh = cfg.n_head, cfg.head_dim
        xr, xk, xv, xa = neighbour_mix(x, self.mu, segments)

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

        if chain:
            if prefix_state is not None or suffix_state is not None or bounds:
                raise ValueError("chain cannot be combined with states or bounds")
            fwd, bwd, final_state = self._chained(chain, k, v, r_heads, a, alpha, write, erase)
            gate = torch.sigmoid(self.Wgate(xr)).view(B, L, H, Dh)
            fused = (gate * fwd + (1.0 - gate) * bwd).reshape(B, L, cfg.d_model)
            return self.Wo(fused), final_state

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

        def both_directions(*ys: torch.Tensor) -> list[torch.Tensor]:
            # alpha's dtype: float32 even when autocast halves the rest.  One
            # tensor at a time, not stacked: unstacking outside a compiled
            # graph (before the fla kernel) costs a stack-sized zero tensor
            # per input in the backward pass.
            return [torch.cat([y, y.flip(1)]).to(alpha.dtype) for y in ys]

        # The backward direction reads the sequence reversed, and starts again
        # from zero at the end of each segment.
        reset = {}
        if bounds:
            reset = dict(reset_at=tuple(L - p for p in reversed(bounds)),
                         reset_rows=slice(B, None))
        out, final_states = run_delta_scan(
            cfg, *both_directions(k, v, r_heads, a, alpha),
            *both_directions(write, erase), init_state, **reset)
        fwd, bwd = out[:B], out[B:].flip(1)
        final_state = final_states[:B]

        gate = torch.sigmoid(self.Wgate(xr)).view(B, L, H, Dh)
        fused = (gate * fwd + (1.0 - gate) * bwd).reshape(B, L, cfg.d_model)
        return self.Wo(fused), final_state

    def _chained(self, n, k, v, r, a, alpha, write, erase):
        """Both directions for ``chain`` rows; returns (fwd, bwd, incoming states).

        The forward state is linear in where it starts: a row started from S
        ends at S A + E and reads out o0_t + S u_t, where E and o0 come from
        scanning the row from zero, and A and u from scanning it from the
        identity with nothing written.  One scan of every row three times
        (from zero, from the identity, reversed for the backward direction)
        and n small products per layer then give each row's incoming state,
        exactly as a scan through the whole sequence would.
        """
        R, L, H, Dh = k.shape
        if R % n:
            raise ValueError(f"{R} rows do not split into chains of {n}")
        dtype = alpha.dtype

        def three(y, fwd_identity=None):
            middle = y if fwd_identity is None else fwd_identity
            return torch.cat([y, middle, y.flip(1)]).to(dtype)

        zeros = k.new_zeros(R, H, Dh, Dh, dtype=dtype)
        identity = torch.eye(Dh, dtype=dtype, device=k.device).expand(R, H, Dh, Dh)
        out, ends = run_delta_scan(
            self.config, three(k), three(v), three(r), three(a), three(alpha),
            three(write, torch.zeros_like(write)), three(erase),
            torch.cat([zeros, identity, zeros]))
        from_zero, from_identity, bwd = out.split(R)
        offsets, transitions = ends[:R], ends[R:2 * R]
        with torch.autocast(device_type=k.device.type, enabled=False):
            offsets = offsets.view(R // n, n, H, Dh, Dh)
            transitions = transitions.view(R // n, n, H, Dh, Dh)
            state = zeros[: R // n]
            incoming = []
            for i in range(n):
                incoming.append(state)
                state = torch.matmul(state, transitions[:, i]) + offsets[:, i]
            incoming = torch.stack(incoming, 1).view(R, H, Dh, Dh)
            fwd = from_zero + torch.einsum("rhvk,rlhk->rlhv", incoming, from_identity)
        return fwd, bwd.flip(1), incoming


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

    def forward(self, x: torch.Tensor, context_len: int = 0,
                segments: tuple[torch.Tensor, torch.Tensor] | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """The token shift stays inside ``segments`` (see BiDeltaTimeMix); the
        first ``context_len`` positions, clean context, are left out of the
        load-balancing loss."""
        xr, xk = neighbour_mix(x, self.mu, segments)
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
            if context_len:
                top_idx = top_idx.view(B, L)[:, context_len:].reshape(-1)
                router_probs = router_probs.view(B, L, -1)[:, context_len:].reshape(top_idx.numel(), -1)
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
                prefix_state=None, suffix_state=None,
                context_len=0, context_t_emb=None, bounds=(), segments=None, chain=0):
        """With ``context_len``, the first positions are clean context and are
        conditioned on ``context_t_emb`` instead of ``t_emb``.  ``bounds`` and
        ``segments``: see BiDeltaTimeMix."""
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = self.ln1(x)
        if context_len:
            c_scale, c_shift = self.film(context_t_emb).chunk(2, dim=-1)
            h = torch.cat([
                h[:, :context_len] * (1.0 + c_scale[:, None]) + c_shift[:, None],
                h[:, context_len:] * (1.0 + scale[:, None]) + shift[:, None],
            ], dim=1)
        else:
            h = h * (1.0 + scale[:, None]) + shift[:, None]
        mixed, final_state = self.time_mix(
            h, t, write_gate, uncertainty, prefix_state, suffix_state, bounds, segments, chain
        )
        x = x + self.drop(mixed)
        channel_out, aux = self.channel_mix(self.ln2(x), context_len, segments)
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

    accepts_context = True  # forward(context=...): see diffusion_loss

    def __init__(self, config: Tide7Config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.emb = nn.Embedding(config.vocab_size + 1, d)  # last row = [MASK]
        # Without absolute positions the scan alone orders the tokens, and the
        # state can be carried past any length.  (Creation and initialisation
        # order kept, so that seeded models with positions start as before.)
        self.pos = nn.Embedding(config.max_len, d) if config.absolute_positions else None
        nn.init.normal_(self.emb.weight, std=0.02)
        if self.pos is not None:
            nn.init.normal_(self.pos.weight, std=0.02)
        self._segment_cache: dict = {}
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

    def compile_blocks(self, **kwargs) -> None:
        """Compile each layer in place (parameter names do not change); extra
        arguments go to ``torch.compile``.

        A step is thousands of tiny GPU operations and spends most of its time
        launching them; compiling fuses them.  Layers share the compiled code,
        so this starts faster than compiling the whole model, whose masked-
        position indexing changes shape every step.
        """
        for block in self.blocks:
            # Expert routing branches on the data, which cannot be compiled.
            (block.time_mix if self.config.num_experts else block).compile(**kwargs)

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
        context: torch.Tensor | None = None,      # (B, C) clean ids
        chain: int = 0,
    ) -> ModelOutput:
        """Denoise ``x_t``.  Earlier text comes either as ``prefix_states`` from
        :meth:`encode_states`, or as ``context`` ids, read in the same pass:
        each layer then runs over context and block together, which gives the
        same result with half as many layer calls.  ``context`` starts at
        ``position_offset``; outputs cover only ``x_t``.

        With ``config.block_local_context``, clean context (``context``, or
        ``x_t`` itself when encoding with ``return_states``) is read in
        block-sized segments aligned to its end: each segment's backward
        direction and token shift stay inside it.  Generation that adds each
        finished block to the states then computes exactly what training did,
        so the states can be carried forward instead of re-encoding.

        ``chain`` (see BiDeltaTimeMix): the rows of ``x_t`` are consecutive
        blocks of longer sequences, and ``states`` are the forward states
        coming into each row; :meth:`block_states` uses it."""
        cfg = self.config
        B, L = x_t.shape
        C = 0 if context is None else context.shape[1]
        if C and (prefix_states or suffix_states or return_states):
            raise ValueError("context cannot be combined with states")
        if chain and (C or prefix_states or suffix_states or self.pos is not None):
            raise ValueError("chain needs a model without positions, and no context or states")
        if self.pos is not None and position_offset + C + L > cfg.max_len:
            raise ValueError(
                f"position_offset + length ({position_offset + C + L}) exceeds "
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
        t_emb = self.time_emb(t, dt)
        context_t_emb = None
        if C:
            # Context as encode_states sees it: clean, certain, at t = dt = 0.
            write_gate = torch.cat([torch.ones_like(write_gate[:, :1]).expand(B, C), write_gate], 1)
            uncertainty = torch.cat([torch.zeros_like(uncertainty[:, :1]).expand(B, C), uncertainty], 1)
            zeros = torch.zeros_like(t)
            context_t_emb = self.time_emb(zeros, zeros)
            t = torch.cat([zeros[:, None].expand(B, C), t[:, None].expand(B, L)], 1)

        h = self.emb(x_t if not C else torch.cat([context, x_t], 1))
        if self.pos is not None:
            positions = torch.arange(position_offset, position_offset + C + L, device=x_t.device)
            h = h + self.pos(positions)[None]
        bounds = self._segment_bounds(C if C else L if return_states else 0)
        if C:
            bounds = (*bounds, C)
        segments = self._segment_masks(C + L, bounds, x_t.device) if bounds else None
        if self_cond_ids is not None:
            conf = self_cond_conf if self_cond_conf is not None else torch.ones_like(confidence)
            extra = self.self_cond_proj(self.emb(self_cond_ids)) * conf[:, :, None]
            h = h + extra if not C else torch.cat([h[:, :C], h[:, C:] + extra], 1)
        h = self.drop(h)

        aux_total = h.new_zeros(())
        states: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            h, final_state, aux = block(
                h, t, t_emb, write_gate, uncertainty,
                prefix_state=prefix_states[i] if prefix_states else None,
                suffix_state=suffix_states[i] if suffix_states else None,
                context_len=C, context_t_emb=context_t_emb,
                bounds=bounds, segments=segments, chain=chain,
            )
            aux_total = aux_total + aux
            if return_states:
                states.append(final_state)
        h = self.ln_out(h[:, C:])
        return ModelOutput(
            logits=self.compute_logits(h, logit_positions),
            confidence_logits=self.confidence_head(h).squeeze(-1),
            aux_loss=aux_total / max(1, cfg.n_layer),
            hidden=h,
            states=states if return_states else None,
        )

    def _segment_bounds(self, context_len: int) -> tuple[int, ...]:
        """Where block-sized segments of clean context start, aligned so that
        the last one ends at ``context_len`` (none without block-local context)."""
        size = self.config.block_size
        if not self.config.block_local_context or context_len <= size:
            return ()
        return tuple(range(context_len % size or size, context_len, size))

    def _segment_masks(self, length, bounds, device):
        """Cached segment_ends masks: building them copies to the GPU."""
        key = (length, bounds, device)
        if key not in self._segment_cache:
            self._segment_cache[key] = segment_ends(length, bounds, device)
        return self._segment_cache[key]

    def block_states(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Per-layer forward states coming into every block of the clean
        sequences ``x`` (B, n * block_size), as (B * n, n_head, head_dim,
        head_dim), block-major within each sequence; zero before the first.
        Keeps gradients.  This is what :meth:`encode_states` gives for each
        prefix of whole blocks, from one pass over ``x``."""
        cfg = self.config
        B, N = x.shape
        if not cfg.block_local_context or N % cfg.block_size:
            raise ValueError("block_states needs block-local context and whole blocks")
        n = N // cfg.block_size
        rows = x.reshape(B * n, cfg.block_size)
        out = self.forward(
            rows,
            t=torch.zeros(B * n, device=x.device),
            revealed=torch.ones_like(rows, dtype=torch.bool),
            confidence=torch.ones_like(rows, dtype=torch.float32),
            return_states=True,
            logit_positions=torch.zeros_like(rows, dtype=torch.bool),
            chain=n,
        )
        return out.states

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
