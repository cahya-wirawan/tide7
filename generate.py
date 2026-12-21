"""Generate text from a trained TIDE-7 checkpoint.

Character-level checkpoint:

    python generate.py --checkpoint checkpoints/tide7.pt --prompt "the tide "

Token-level checkpoint (prompt as comma-separated token ids):

    python generate.py --checkpoint checkpoints/base.pt --prompt-ids 464,3290
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tide7 import Tide7, Tide7Config, generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="",
                        help="character prompt (checkpoint must contain chars)")
    parser.add_argument("--prompt-ids", type=str, default="",
                        help="comma-separated token ids")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--steps-per-block", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--confidence-threshold", type=float, default=0.9)
    parser.add_argument("--use-ema", action="store_true",
                        help="sample from EMA weights (usually better)")
    parser.add_argument("--scan-mode", choices=["chunked", "sequential", "triton", "fla"],
                        default=None, help="override checkpoint scan implementation")
    parser.add_argument("--eos-id", type=int, default=None)
    parser.add_argument("--context-len", type=int, default=None,
                        help="context length the model was trained with; default: "
                             "the checkpoint's, or its block size for checkpoints "
                             "that do not record it, or 0 for models that can carry "
                             "their state. 0 keeps all text in the state")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = Tide7Config.from_dict(checkpoint["config"])
    if args.scan_mode is not None:
        config.scan_mode = args.scan_mode
    model = Tide7(config).to(device)
    model.load_state_dict(checkpoint["ema" if args.use_ema and "ema" in checkpoint
                                     else "model"])
    model.eval()
    context_len = args.context_len
    if context_len is None:
        if config.block_local_context and not config.absolute_positions:
            context_len = 0  # carry the state: exact, and no length limit
        else:
            # train.py's default context length is the block size.
            context_len = checkpoint.get("context_len", config.block_size)

    chars = checkpoint.get("chars")
    if args.prompt_ids:
        prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
    elif chars is not None and args.prompt:
        stoi = {c: i for i, c in enumerate(chars)}
        missing = [c for c in args.prompt if c not in stoi]
        if missing:
            raise SystemExit(f"prompt contains characters not in vocab: {missing}")
        prompt_ids = [stoi[c] for c in args.prompt]
    else:
        raise SystemExit("provide --prompt (character checkpoint) or --prompt-ids")

    ids = generate(
        model, prompt_ids, max_new_tokens=args.max_new_tokens,
        steps_per_block=args.steps_per_block, temperature=args.temperature,
        top_p=args.top_p, confidence_threshold=args.confidence_threshold,
        eos_id=args.eos_id, seed=args.seed, context_len=context_len,
    )
    if chars is not None:
        print("".join(chars[i] if i < len(chars) else "�" for i in ids.tolist()))
    else:
        print(",".join(str(i) for i in ids.tolist()))


if __name__ == "__main__":
    main()
