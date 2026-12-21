"""Benchmark TIDE-7 delta-scan implementations.

    python benchmarks/bench_scan.py                 # CPU shapes
    python benchmarks/bench_scan.py --device cuda   # GPU (adds Triton and fla if present)

Reports forward and forward+backward time for the sequential reference,
the chunk-parallel scan (chunk sizes 8/16/32), and the fused Triton kernel
when available.  Correctness against the sequential reference is checked
before timing each shape.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from tide7 import delta_scan, delta_scan_chunked


def make_inputs(B, L, H, Dh, device, requires_grad=False):
    torch.manual_seed(0)
    k = F.normalize(torch.randn(B, L, H, Dh, device=device), dim=-1)
    a = F.normalize(torch.randn(B, L, H, Dh, device=device), dim=-1)
    v = torch.randn(B, L, H, Dh, device=device)
    r = torch.sigmoid(torch.randn(B, L, H, Dh, device=device))
    alpha = torch.rand(B, L, H, Dh, device=device) * 0.6 + 0.35
    write = torch.rand(B, L, H, device=device)
    erase = torch.rand(B, L, H, device=device)
    if requires_grad:
        k.requires_grad_()
        v.requires_grad_()
    return k, v, r, a, alpha, write, erase


def time_fn(fn, device, reps):
    fn()  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(reps):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.time() - start) / reps * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    device = args.device

    modes = {
        "sequential": lambda *x: delta_scan(*x),
        "chunked-8": lambda *x: delta_scan_chunked(*x, chunk_size=8),
        "chunked-16": lambda *x: delta_scan_chunked(*x, chunk_size=16),
        "chunked-32": lambda *x: delta_scan_chunked(*x, chunk_size=32),
    }
    if device == "cuda":
        try:
            from tide7.triton_scan import delta_scan_triton

            modes["triton"] = lambda *x: delta_scan_triton(*x)
        except Exception as exc:  # pragma: no cover
            print(f"triton unavailable: {exc}")
        try:
            import fla  # noqa: F401
            from tide7.fla_scan import delta_scan_fla

            modes["fla"] = lambda *x: delta_scan_fla(*x)
        except ImportError as exc:  # pragma: no cover
            print(f"fla unavailable: {exc}")

    # (label, B, L, H, Dh): generation block, tiny training, small, base-ish.
    shapes = [
        ("gen block (tiny)", 1, 32, 4, 32),
        ("train tiny", 8, 128, 4, 32),
        ("train small", 4, 512, 12, 64),
        ("train base-ish", 2, 512, 32, 64),
        ("long context", 2, 2048, 32, 64),
    ]
    print(f"device={device}")
    for label, B, L, H, Dh in shapes:
        inputs = make_inputs(B, L, H, Dh, device)
        ref_out, ref_state = delta_scan(*inputs)
        print(f"\n{label}: B={B} L={L} H={H} Dh={Dh}")
        for name, fn in modes.items():
            out, state = fn(*inputs)
            err = (out - ref_out).abs().max().item()
            fwd = time_fn(lambda: fn(*inputs), device, args.reps)

            grad_inputs = make_inputs(B, L, H, Dh, device, requires_grad=True)

            def fwd_bwd():
                o, s = fn(*grad_inputs)
                (o.sum() + s.sum()).backward()
                grad_inputs[0].grad = None
                grad_inputs[1].grad = None

            fwd_bwd_ms = time_fn(fwd_bwd, device, max(2, args.reps // 2))
            print(f"  {name:12s} fwd {fwd:8.1f} ms   fwd+bwd {fwd_bwd_ms:8.1f} ms"
                  f"   max err vs sequential {err:.2e}")


if __name__ == "__main__":
    main()
