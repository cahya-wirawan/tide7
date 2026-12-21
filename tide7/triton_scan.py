"""Fused Triton delta-scan kernel for TIDE-7 (CUDA, experimental).

One program per (batch, head) keeps the Dh x Dh recurrent state in SRAM and
streams the sequence in chunks, fusing decay + delta erase + write +
readout into a single kernel with no intermediate HBM traffic.  This is the
same maths as :func:`tide7.model.delta_scan` /
:func:`tide7.model.delta_scan_chunked`.

Status: written against the Triton API but **not yet validated on GPU
hardware** (the development environment for this code had no CUDA device).
It is therefore opt-in via ``scan_mode="triton"``; the default chunked
PyTorch scan is the validated path.  Backward recomputes with the chunked
scan and uses autograd through it, so training gradients are exact even
though the forward is fused.

Enable with ``Tide7Config(..., scan_mode="triton")`` or
``train.py --scan-mode triton`` on a CUDA machine with ``triton`` installed.
"""

from __future__ import annotations

import torch

from .model import delta_scan_chunked, reset_positions, row_mask

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on environment
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _delta_scan_kernel(
        k_ptr, v_ptr, r_ptr, a_ptr, alpha_ptr, write_ptr, erase_ptr,
        init_ptr, out_ptr, final_ptr, keep_ptr, flags_ptr,
        L, H,
        DH: tl.constexpr,
    ):
        pid = tl.program_id(0)          # one program per (batch, head)
        b = pid // H
        h = pid % H
        offs = tl.arange(0, DH)
        rows = tl.arange(0, DH)[:, None]
        cols = tl.arange(0, DH)[None, :]

        state_base = pid * DH * DH
        state = tl.load(init_ptr + state_base + rows * DH + cols).to(tl.float32)
        keep = tl.load(keep_ptr + b)  # 0 where this row restarts at the flagged positions

        for t in range(L):
            flag = tl.load(flags_ptr + t)
            state = state * (1.0 - flag * (1.0 - keep))
            vec_base = ((b * L + t) * H + h) * DH
            gate_base = (b * L + t) * H + h
            k = tl.load(k_ptr + vec_base + offs).to(tl.float32)
            v = tl.load(v_ptr + vec_base + offs).to(tl.float32)
            r = tl.load(r_ptr + vec_base + offs).to(tl.float32)
            a = tl.load(a_ptr + vec_base + offs).to(tl.float32)
            alpha = tl.load(alpha_ptr + vec_base + offs).to(tl.float32)
            write = tl.load(write_ptr + gate_base).to(tl.float32)
            erase = tl.load(erase_ptr + gate_base).to(tl.float32)

            state = state * alpha[None, :]
            state_a = tl.sum(state * a[None, :], axis=1)
            state = state - erase * state_a[:, None] * a[None, :]
            state = state + write * v[:, None] * k[None, :]
            out = tl.sum(state * r[None, :], axis=1)
            tl.store(out_ptr + vec_base + offs, out.to(out_ptr.dtype.element_ty))

        tl.store(final_ptr + state_base + rows * DH + cols,
                 state.to(final_ptr.dtype.element_ty))


class _TritonDeltaScan(torch.autograd.Function):
    """Fused Triton forward; exact backward via chunked-scan recomputation."""

    @staticmethod
    def forward(ctx, k, v, r, a, alpha, write, erase, init_state, chunk_size,
                reset_at, reset_rows):
        B, L, H, Dh = k.shape
        tensors = [t.contiguous() for t in (k, v, r, a, alpha, write, erase)]
        k_c, v_c, r_c, a_c, alpha_c, write_c, erase_c = tensors
        init = (init_state.contiguous() if init_state is not None
                else k.new_zeros(B, H, Dh, Dh))
        out = torch.empty_like(k_c)
        final = torch.empty_like(init)
        flags = torch.zeros(L, dtype=torch.float32, device=k.device)
        resets = reset_positions(reset_at, L)
        if resets:
            flags[list(resets)] = 1.0
            keep = (~row_mask(reset_rows, B, k.device)).to(torch.float32).contiguous()
        else:
            keep = k.new_ones(B, dtype=torch.float32)
        _delta_scan_kernel[(B * H,)](
            k_c, v_c, r_c, a_c, alpha_c, write_c, erase_c,
            init, out, final, keep, flags, L, H, DH=Dh,
        )
        ctx.save_for_backward(k, v, r, a, alpha, write, erase,
                              init_state if init_state is not None
                              else torch.empty(0, device=k.device))
        ctx.chunk_size = chunk_size
        ctx.reset = dict(reset_at=reset_at, reset_rows=reset_rows)
        ctx.has_init = init_state is not None
        return out, final

    @staticmethod
    def backward(ctx, grad_out, grad_final):
        k, v, r, a, alpha, write, erase, init_saved = ctx.saved_tensors
        inputs = [k, v, r, a, alpha, write, erase]
        if ctx.has_init:
            inputs.append(init_saved)
        leaves = [x.detach().requires_grad_(True) for x in inputs]
        with torch.enable_grad():
            out, final = delta_scan_chunked(
                *leaves[:7],
                init_state=leaves[7] if ctx.has_init else None,
                chunk_size=ctx.chunk_size,
                **ctx.reset,
            )
            grads = torch.autograd.grad(
                [out, final], leaves, [grad_out, grad_final],
                allow_unused=True,
            )
        return (*grads[:7], grads[7] if ctx.has_init else None, None, None, None)


def delta_scan_triton(k, v, r, a, alpha, write, erase,
                      init_state=None, chunk_size: int = 32,
                      reset_at: int | tuple[int, ...] | None = None, reset_rows=None):
    """Fused Triton delta scan.  Raises with guidance if unavailable."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "scan_mode='triton' requires the triton package; "
            "install it or use scan_mode='chunked'"
        )
    if not k.is_cuda:
        raise RuntimeError(
            "scan_mode='triton' requires CUDA tensors; "
            "use scan_mode='chunked' on CPU"
        )
    Dh = k.shape[-1]
    if Dh & (Dh - 1) != 0:
        raise RuntimeError(
            f"scan_mode='triton' requires power-of-two head_dim, got {Dh}; "
            "use scan_mode='chunked'"
        )
    return _TritonDeltaScan.apply(k, v, r, a, alpha, write, erase,
                                  init_state, chunk_size, reset_at, reset_rows)
