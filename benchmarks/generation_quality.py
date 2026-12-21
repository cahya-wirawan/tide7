"""How readable is generated text?  Scores character-level checkpoints
(TIDE-7 or Transformer) on the same held-out prompts:

    python benchmarks/generation_quality.py --text-file corpus.txt \
        tide.pt t32.pt other.pt:256

Each checkpoint is PATH or PATH:CONTEXT_LEN.  Without a context length, the
one the checkpoint records is used, else its block size; checkpoints from
before context_len was recorded need it given when it differed.
PATH:N:carry instead gives the model an N-character prompt and carries its
state from block to block (generate with context_len=0), as models trained
with --block-local-context can do exactly.

Every model continues the same held-out passages with the same seeds, and
gets as much of each passage as its context length.  Reported per model:

* real words: share of generated words, of --min-word-len letters or more,
  that occur at least --min-count times in the training text, with its
  standard error across prompts.  The first and last word of each sample
  are skipped, since they may be cut off.
* distinct: share of those words that differ from each other.  Repetitive
  text such as "nine one nine nine" scores high on real words but low here.

The first line scores the real continuations of the same prompts, for
reference.  Short words are left out because random letters often spell one.  With the
defaults this takes about a minute per model on a GPU.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from tide7 import generate
from transformer_baseline import load_model


MAX_CONTEXT = 4096  # prompts end at least this far into the held-out text


def score(samples: list[str], vocabulary: set[str], min_word_len: int = 4
          ) -> tuple[float, float, float, int]:
    """(real-word share, its standard error across samples, distinct share,
    words counted) for ``samples``, skipping each sample's first and last
    word."""
    per_sample = [[w for w in s.split()[1:-1] if len(w) >= min_word_len]
                  for s in samples]
    words = [w for ws in per_sample for w in ws]
    if not words:
        return 0.0, 0.0, 0.0, 0
    rates = torch.tensor([sum(w in vocabulary for w in ws) / len(ws)
                          for ws in per_sample if ws])
    error = rates.std().item() / len(rates) ** 0.5 if len(rates) > 1 else 0.0
    real = sum(w in vocabulary for w in words) / len(words)
    return real, error, len(set(words)) / len(words), len(words)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", metavar="PATH[:CONTEXT_LEN]")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.05,
                        help="held-out tail the prompts come from (as train.py)")
    parser.add_argument("--prompts", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=192,
                        help="characters to generate per prompt")
    parser.add_argument("--steps-per-block", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--min-word-len", type=int, default=4)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--show", type=int, default=1,
                        help="samples to print per model")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = args.text_file.read_text(encoding="utf-8")
    split = len(text) - int(len(text) * args.val_fraction)
    counts = Counter(text[:split].split())
    vocabulary = {w for w, c in counts.items() if c >= args.min_count}
    held_out = text[split:]

    models = []
    for item in args.checkpoints:
        path, _, given = item.partition(":")
        given, _, mode = given.partition(":")
        if mode not in ("", "carry"):
            raise SystemExit(f"unknown mode {mode!r} in {item}; the only one is carry")
        model, saved = load_model(path, device)
        if args.use_ema and "ema" in saved:
            model.load_state_dict(saved["ema"])
        context_len = (int(given) if given else
                       saved.get("context_len", model.config.block_size))
        if not saved.get("chars"):
            raise SystemExit(f"{path} is not a character-level checkpoint")
        models.append((path, model, saved["chars"], context_len, mode == "carry"))

    # Prompts end at the same places for every model and in every run (for a
    # given seed and text); each model sees as much text before that point as
    # its context length.
    if max(n for _, _, _, n, _ in models) > MAX_CONTEXT:
        raise SystemExit(f"context lengths above {MAX_CONTEXT} are not supported")
    generator = torch.Generator().manual_seed(args.seed)
    ends = (MAX_CONTEXT + torch.randint(len(held_out) - MAX_CONTEXT - args.tokens,
                                        (args.prompts,), generator=generator)).tolist()

    real, error, distinct, n = score(
        [held_out[end:end + args.tokens] for end in ends], vocabulary,
        args.min_word_len)
    print(f"real text (reference)\n"
          f"    real words {100 * real:.1f}% +- {100 * error:.1f}  "
          f"distinct {100 * distinct:.1f}%  ({n} words)")

    for path, model, chars, context_len, carry in models:
        stoi = {c: i for i, c in enumerate(chars)}
        samples = []
        for i, end in enumerate(ends):
            prompt = [stoi[c] for c in held_out[end - context_len:end]]
            ids = generate(model, prompt, max_new_tokens=args.tokens,
                           steps_per_block=args.steps_per_block,
                           temperature=args.temperature, seed=args.seed + i,
                           context_len=0 if carry else context_len)
            samples.append("".join(chars[j] for j in ids[len(prompt):].tolist()))
        real, error, distinct, n = score(samples, vocabulary, args.min_word_len)
        how = f"prompt {context_len}, state carried" if carry else f"context {context_len}"
        print(f"{path} ({how})\n"
              f"    real words {100 * real:.1f}% +- {100 * error:.1f}  "
              f"distinct {100 * distinct:.1f}%  ({n} words)")
        for sample in samples[:args.show]:
            print(f"    {sample!r}")


if __name__ == "__main__":
    main()
