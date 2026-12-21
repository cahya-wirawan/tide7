"""TIDE-7's delta scan on flash-linear-attention's chunked RWKV-7 kernel.

CUDA only; needs ``pip install fla-core``.  Select it with
``scan_mode="fla"`` (``--scan-mode fla``).

fla's operation (``chunk_rwkv7``, a diagonal-plus-low-rank delta rule) keeps
the state as K x V, the transpose ``T = S^T`` of TIDE-7's V x K state, and
computes

    T_t = diag(exp(gk_t)) T_{t-1} + b_t (a_t^T T_{t-1}) + k_t v_t^T,  o_t = T_t^T q_t.

TIDE-7's update, transposed, is

    T_t = diag(alpha_t) T_{t-1} - erase_t a_t (a_t^T diag(alpha_t) T_{t-1})
          + write_t k_t v_t^T,                                  o_t = T_t^T r_t,

so gk = log(alpha), fla's a = alpha * a, b = -erase * a, v = write * v and
q = r with scale 1.  A reset (``reset_at``) splits the reset rows into two
sequences, which fla's variable-length mode (``cu_seqlens``) keeps apart.

The kernel's matmuls run in TF32, so it agrees with the other scans to about
1e-3 rather than 1e-6.  Inputs stay float32: in bfloat16 the decay gradient
was off by up to 10%.  It is about twice as fast as the compiled chunked
scan from a few hundred tokens on, and it is left out of ``torch.compile``,
whose compile time for the chunked scan grows with the number of chunks.
"""

from __future__ import annotations

import warnings

import torch

from .model import reset_positions, row_mask

# fla warns on every float32 call; float32 is chosen deliberately (see above).
warnings.filterwarnings("ignore", message="ChunkDeltaRuleFunction does not support float32")

_segments: dict = {}


def _segment_layout(N: int, L: int, resets: tuple[int, ...], rows: tuple[bool, ...], device):
    """Sequence boundaries when the selected rows restart at each of
    ``resets`` (all inside (0, L)), with the index of each row's first and
    last sequence.  Cached: building them copies to the GPU, which would
    stall the queued work every call."""
    key = (N, L, resets, rows, device)
    if key not in _segments:
        bounds, first, last = [0], [], []
        for i in range(N):
            first.append(len(bounds) - 1)
            if rows[i]:
                bounds.extend(i * L + p for p in resets)
            bounds.append((i + 1) * L)
            last.append(len(bounds) - 2)
        cu_cpu = torch.tensor(bounds)
        _segments[key] = (cu_cpu.to(device), cu_cpu,
                          torch.tensor(first, device=device), torch.tensor(last, device=device))
    return _segments[key]


@torch.compiler.disable  # fla's kernels run as they are, between compiled graphs
def _chunk_rwkv7(xs, init, reset_at, reset_rows):
    try:
        from fla.ops.rwkv7 import chunk_rwkv7
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("scan_mode='fla' needs flash-linear-attention: "
                           "pip install fla-core") from exc
    N, L, H, Dh = xs[0].shape
    resets = tuple(p for p in reset_positions(reset_at, L) if p > 0)
    split = bool(resets)
    cu = cu_cpu = None
    if split:
        rows = torch.zeros(N, dtype=torch.bool)
        rows[reset_rows if isinstance(reset_rows, slice) else reset_rows.cpu()] = True
        cu, cu_cpu, first, last = _segment_layout(N, L, resets, tuple(rows.tolist()), xs[0].device)
        xs = [x.reshape(1, N * L, H, Dh) for x in xs]
        if init is not None:
            init = init.new_zeros(len(cu_cpu) - 1, H, Dh, Dh).index_copy(0, first, init)
    out, state = chunk_rwkv7(*xs, scale=1.0, initial_state=init, output_final_state=True,
                             cu_seqlens=cu, cu_seqlens_cpu=cu_cpu)
    if split:
        out, state = out.reshape(N, L, H, Dh), state[last]
    return out, state


def delta_scan_fla(
    k: torch.Tensor, v: torch.Tensor, r: torch.Tensor, a: torch.Tensor,
    alpha: torch.Tensor, write: torch.Tensor, erase: torch.Tensor,
    init_state: torch.Tensor | None = None,
    reset_at: int | tuple[int, ...] | None = None,
    reset_rows: torch.Tensor | slice | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same arguments and results as :func:`tide7.model.delta_scan`.
    ``reset_rows`` is best given as a slice: a bool tensor has to be read
    back from the GPU.  The mapping onto fla's inputs stays outside the
    kernel call, so that ``torch.compile`` fuses it with the layer."""
    if not k.is_cuda:
        raise RuntimeError("scan_mode='fla' needs CUDA tensors; use scan_mode='chunked' on CPU")
    N = k.shape[0]
    in_dtype = k.dtype
    f32 = lambda x: x.to(torch.float32)
    k, v, r, a, alpha = map(f32, (k, v, r, a, alpha))
    write, erase = f32(write)[..., None], f32(erase)[..., None]
    xs = [r, torch.log(alpha), k, write * v, alpha * a, -erase * a]
    init = None if init_state is None else f32(init_state).transpose(-1, -2)
    if init is not None and reset_at is not None and 0 in reset_positions(reset_at, k.shape[1]):
        init = init * (~row_mask(reset_rows, N, k.device)).to(init.dtype)[:, None, None, None]
    out, state = _chunk_rwkv7(xs, init, reset_at, reset_rows)
    return out.to(in_dtype), state.transpose(-1, -2).to(in_dtype)
