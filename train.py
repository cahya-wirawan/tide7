"""Train TIDE-7.

Quick start (character-level smoke run on the built-in corpus):

    python train.py --preset tiny --steps 300 --prompt "the tide "

Train on your own text file (character level):

    python train.py --preset small --text-file corpus.txt --steps 20000

Train on pre-tokenised data (recommended at scale; e.g. BPE token ids saved
as a flat uint16/uint32 binary file, nanoGPT-style):

    python train.py --preset base --token-file train.bin --vocab-size 50257 \
        --batch-size 32 --grad-accum 4 --steps 100000 --bf16

Stage 2 (shortcut consistency, enables 4-8 steps/block at inference):

    python train.py --preset base --token-file train.bin --vocab-size 50257 \
        --resume checkpoints/base.pt --consistency-weight 1.0 \
        --self-cond-prob 0.5 --lr 1e-4 --steps 20000

Multi-GPU (DDP):

    torchrun --nproc_per_node=8 train.py --preset base --token-file train.bin \
        --vocab-size 50257 --batch-size 16 --grad-accum 2 --bf16

Each training example is ``context_len`` clean context tokens followed by
one ``block_size`` target block.  The context is compressed into recurrent
states and only the target block is masked and supervised, exactly matching
blockwise generation.  With ``--all-blocks`` every block of the example is a
target, each after the clean text before it.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from tide7 import (DiffusionLossModule, Tide7, Tide7Config, diffusion_loss,
                   generate, preset)
from tide7.codec import Codec

BUILTIN_CORPUS = """
the tide comes in and the tide goes out. the moon pulls the water and the
water answers. a wave is not a thing but a pattern moving through things.
the river remembers every stone it has touched, yet it never touches the
same stone twice in the same way. in the garden the wisteria blooms in
silver after the rain, and the pond holds the sky upside down. she walks
the stone path slowly, listening to the ducks, counting the petals as
they fall. diffusion is forgetting in reverse: first the words dissolve
into noise, then, step by step, the noise remembers how to be a sentence.
a recurrent wave carries the past forward, decaying gently, so that what
matters most is what happened most recently, and what happened long ago
still colours the present like light through deep water. the model reads
in both directions at once, forward like a river and backward like the
tide, and where the two currents meet, a masked word becomes clear.
""".strip()


class TokenData:
    """Random-window batcher over a flat token stream (tensor or memmap)."""

    def __init__(self, data, seq_len: int, seed: int):
        self.data = data
        self.seq_len = seq_len
        self.generator = torch.Generator().manual_seed(seed)

    def batch(self, batch_size: int, device) -> torch.Tensor:
        n = len(self.data)
        ix = torch.randint(n - self.seq_len, (batch_size,), generator=self.generator)
        if isinstance(self.data, torch.Tensor):
            batch = torch.stack([self.data[i:i + self.seq_len] for i in ix.tolist()])
        else:  # numpy memmap
            import numpy as np

            batch = torch.from_numpy(
                np.stack([np.asarray(self.data[i:i + self.seq_len], dtype=np.int64)
                          for i in ix.tolist()])
            )
        return batch.to(device, non_blocking=True)


def split_data(data, val_fraction: float, seq_len: int):
    """Hold out the last ``val_fraction`` of the stream.  Returns (train, val);
    val is None when ``val_fraction`` is 0.  The split is contiguous, so no
    training window overlaps the validation text."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    n_val = int(len(data) * val_fraction)
    n_train = len(data) - n_val
    if n_train <= seq_len or (val_fraction > 0 and n_val <= seq_len):
        raise ValueError(
            f"train ({n_train}) and validation ({n_val}) splits must each be "
            f"longer than one example ({seq_len} tokens); use more data, a "
            f"different val_fraction (0 disables validation), or a shorter context"
        )
    return data[:n_train], data[n_train:] if val_fraction > 0 else None


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """AdamW groups: weight decay on matrices only.

    The memory-horizon parameters are (n_head, head_dim) but are not weight
    matrices: shrinking them to 0 forces softplus(0) = ln 2 decay per token,
    i.e. every channel forgets with a half-life of one token.
    """
    exempt = ("decay_base", "beta", "eta")
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        skip = param.ndim < 2 or "emb" in name or name.rsplit(".", 1)[-1] in exempt
        (no_decay if skip else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data
    p.add_argument("--text-file", type=Path, default=None,
                   help="UTF-8 text file; trains at character level")
    p.add_argument("--token-file", type=Path, default=None,
                   help="flat binary token-id file (see --token-dtype)")
    p.add_argument("--token-dtype", choices=["uint16", "uint32"], default="uint16")
    p.add_argument("--vocab-size", type=int, default=None,
                   help="required with --token-file")
    p.add_argument("--tokenizer", type=Path, default=None,
                   help="tokenizer.json for --token-file (default: one next to the token "
                        "file, if present); stored in checkpoints, encodes --prompt")
    p.add_argument("--val-fraction", type=float, default=0.05,
                   help="held out from the end of the data for eval (0 disables)")
    # Model
    p.add_argument("--preset", choices=["tiny", "mini", "small", "base", "large"], default="tiny")
    p.add_argument("--block-size", type=int, default=None, help="override preset block size")
    p.add_argument("--scan-mode", choices=["chunked", "sequential", "triton", "fla"],
                   default=None, help="delta-scan implementation (default: chunked)")
    p.add_argument("--chunk-size", type=int, default=None,
                   help="chunk-parallel scan chunk size (1-32, default 32)")
    p.add_argument("--no-absolute-positions", action="store_true",
                   help="drop the position table: the scan alone orders tokens (new models only)")
    p.add_argument("--block-local-context", action="store_true",
                   help="encode context in block-sized segments, so that generation can "
                        "carry the state forward exactly (new models only)")
    p.add_argument("--head-rank", type=int, default=None,
                   help="rank of the factorised vocabulary head (new models only; the "
                        "preset's otherwise, e.g. 64 for mini: raise it for large vocabularies)")
    p.add_argument("--classic-channel-mix", action="store_true",
                   help="wider channel mix: shared expert 4*d_model, gated "
                        "routed experts (default: 2*d_model, ungated)")
    p.add_argument("--context-len", type=int, default=None,
                   help="clean context tokens per example (default: block_size, "
                        "or the checkpoint's on --resume)")
    p.add_argument("--all-blocks", action="store_true",
                   help="train on every block of each example, each after the clean text "
                        "before it, instead of only the last; needs --block-local-context "
                        "and --no-absolute-positions (evaluation still scores the last block)")
    # Optimisation
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=None,
                   help="default: 2%% of steps")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", help="bfloat16 autocast (CUDA)")
    p.add_argument("--compile", action="store_true", help="compile the layers: about twice as fast after up to "
                        "a minute of compiling; worth it beyond ~1,000 steps")
    # Loss terms / stages
    p.add_argument("--consistency-weight", type=float, default=0.0,
                   help=">0 enables stage-2 shortcut-consistency training (EMA teacher)")
    p.add_argument("--calibration-weight", type=float, default=0.1)
    p.add_argument("--self-cond-prob", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    # Checkpointing / logging / sampling
    p.add_argument("--out", type=Path, default=Path("checkpoints/tide7.pt"))
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--prompt", type=str, default="",
                   help="prompt to sample from after training (text, or token data "
                        "with a tokenizer)")
    p.add_argument("--sample-tokens", type=int, default=128)
    p.add_argument("--sample-steps", type=int, default=8,
                   help="denoising steps per block when sampling")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---- distributed setup -------------------------------------------------
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    is_main = rank == 0
    device = (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + rank)

    # ---- data --------------------------------------------------------------
    chars: list[str] | None = None
    codec: Codec | None = None
    if args.token_file is not None:
        if args.vocab_size is None:
            raise SystemExit("--vocab-size is required with --token-file")
        import numpy as np

        data = np.memmap(args.token_file, dtype=np.dtype(args.token_dtype), mode="r")
        vocab_size = args.vocab_size
        tokenizer = args.tokenizer or args.token_file.parent / "tokenizer.json"
        if args.tokenizer is not None or tokenizer.exists():
            codec = Codec.load_tokenizer(tokenizer)
            if codec.vocab_size > vocab_size:
                raise SystemExit(f"the tokenizer has {codec.vocab_size} tokens, "
                                 f"more than --vocab-size {vocab_size}")
    else:
        text = (args.text_file.read_text(encoding="utf-8")
                if args.text_file else BUILTIN_CORPUS * 200)
        chars = sorted(set(text) | set(args.prompt))
        stoi = {c: i for i, c in enumerate(chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        vocab_size = len(chars)
        codec = Codec(chars=chars)

    # ---- model -------------------------------------------------------------
    resume_checkpoint = None
    if args.resume is not None:
        # Resuming keeps the checkpoint's architecture; --preset is ignored.
        if args.classic_channel_mix:
            raise SystemExit("--classic-channel-mix cannot change a resumed model")
        resume_checkpoint = torch.load(args.resume, map_location=device,
                                       weights_only=False)
        config = Tide7Config.from_dict(resume_checkpoint["config"])
        if config.vocab_size != vocab_size or resume_checkpoint.get("chars") != chars:
            raise SystemExit("the data's vocabulary differs from the checkpoint's; "
                             "resume with the same text and --prompt characters "
                             "(or the same --vocab-size)")
    else:
        config = preset(args.preset, vocab_size)
        if args.classic_channel_mix:
            config.d_ff = 4 * config.d_model
            config.expert_gated = True
        config.absolute_positions = not args.no_absolute_positions
        config.block_local_context = args.block_local_context
        if args.head_rank is not None:
            config.head_rank = args.head_rank
    if args.block_size is not None:
        config.block_size = args.block_size
    if args.scan_mode is not None:
        config.scan_mode = args.scan_mode
    if args.chunk_size is not None:
        if not 1 <= args.chunk_size <= 32:
            raise SystemExit("--chunk-size must be in [1, 32]")
        config.chunk_size = args.chunk_size
    context_len = args.context_len
    if context_len is None:  # a resumed run keeps its context length
        context_len = (resume_checkpoint or {}).get("context_len", config.block_size)
    seq_len = context_len + config.block_size
    if args.all_blocks and (not config.block_local_context or config.absolute_positions
                            or context_len % config.block_size):
        raise SystemExit("--all-blocks needs a model with block-local context and no "
                         "absolute positions, and a context length that is whole blocks")
    try:
        train_split, val_split = split_data(data, args.val_fraction, seq_len)
    except ValueError as exc:
        raise SystemExit(str(exc))

    model = Tide7(config).to(device)
    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    optimiser = torch.optim.AdamW(
        param_groups(model, args.weight_decay),
        lr=args.lr, betas=(0.9, 0.95),
        fused=torch.cuda.is_available(),
    )
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, args.steps // 50)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)

    start_step = 0
    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint.get("ema", checkpoint["model"]))
        if "optimiser" in checkpoint:
            try:
                optimiser.load_state_dict(checkpoint["optimiser"])
            except ValueError:  # saved with different parameter groups
                if is_main:
                    print("checkpoint's optimiser state does not fit the current "
                          "parameter groups; starting with a fresh optimiser")
        start_step = int(checkpoint.get("step", 0))
        if is_main:
            print(f"resumed from {args.resume} at step {start_step}")

    if args.compile:
        model.compile_blocks()
    loss_module: torch.nn.Module = DiffusionLossModule(model)
    if distributed:
        loss_module = DDP(loss_module, device_ids=[local_rank]
                          if torch.cuda.is_available() else None,
                          find_unused_parameters=True)

    train_data = TokenData(train_split, seq_len, seed=args.seed + 1000 * rank)
    tokens_per_step = (args.batch_size * args.grad_accum * world_size
                       * (seq_len if args.all_blocks else config.block_size))
    if is_main:
        print(f"device={device} world_size={world_size} "
              f"preset={args.preset if args.resume is None else 'from checkpoint'} "
              f"vocab={vocab_size} params={model.num_parameters():,} "
              f"context={context_len} block={config.block_size} "
              f"supervised tokens/step={tokens_per_step:,} "
              f"train tokens={len(train_split):,} "
              f"val tokens={len(val_split) if val_split is not None else 0:,}")

    def save_checkpoint(step: int) -> None:
        if not is_main:
            return
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": config.__dict__,
            "chars": chars,
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "step": step,
            "context_len": context_len,
            "tokenizer": codec.to_json() if codec is not None else None,
        }, args.out)

    def evaluate(split) -> tuple[float, dict[str, float]]:
        """Mean diffusion loss on ``split``, overall and per noise band."""
        # Fixed windows, masks and noise levels: the 1/t-weighted loss is very
        # high-variance under random t, so eval must be deterministic to be
        # comparable across checkpoints.  fork_rng restores the CPU and CUDA
        # states afterwards, so eval does not disturb the training noise.
        model.eval()
        levels = [0.05 + 0.1 * i for i in range(10)]  # one batch per level
        bands: dict[str, list[float]] = {"low": [], "mid": [], "high": []}
        eval_data = TokenData(split, seq_len, seed=12345)
        rng_devices = [local_rank] if torch.cuda.is_available() else []
        with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(999)
            for level in levels:
                loss = diffusion_loss(
                    model, eval_data.batch(args.batch_size, device),
                    context_len=context_len,
                    calibration_weight=args.calibration_weight,
                    t=torch.full((args.batch_size,), level, device=device),
                ).diffusion.item()
                band = "low" if level < 1 / 3 else "mid" if level < 2 / 3 else "high"
                bands[band].append(loss)
        model.train()
        mean = sum(sum(losses) for losses in bands.values()) / len(levels)
        return mean, {name: sum(losses) / len(losses) for name, losses in bands.items()}

    # ---- training loop -----------------------------------------------------
    model.train()
    start_time = time.time()
    running = {"total": 0.0, "diffusion": 0.0, "acc": 0.0, "n": 0}
    for step in range(start_step + 1, start_step + args.steps + 1):
        for group in optimiser.param_groups:
            group["lr"] = lr_at(step - start_step)
        optimiser.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            batch = train_data.batch(args.batch_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.bf16 and torch.cuda.is_available()):
                loss = loss_module(
                    batch, context_len=context_len,
                    ema_model=ema_model if args.consistency_weight > 0 else None,
                    consistency_weight=args.consistency_weight,
                    calibration_weight=args.calibration_weight,
                    self_cond_prob=args.self_cond_prob,
                    all_blocks=args.all_blocks,
                )
            (loss.total / args.grad_accum).backward()
            running["total"] += loss.total.item() / args.grad_accum
            running["diffusion"] += loss.diffusion.item() / args.grad_accum
            running["acc"] += loss.masked_acc / args.grad_accum
        running["n"] += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimiser.step()

        # EMA update (teacher for consistency + usually the best sampler).
        with torch.no_grad():
            decay = args.ema_decay
            # All parameters in a few GPU operations rather than two for each.
            torch._foreach_lerp_(list(ema_model.parameters()),
                                 list(model.parameters()), 1 - decay)
            for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
                ema_buffer.copy_(buffer)

        if is_main and (step % args.log_every == 0 or step == start_step + 1):
            n = max(1, running["n"])
            elapsed = time.time() - start_time
            print(f"step {step:6d}  loss {running['total'] / n:.4f}  "
                  f"diffusion {running['diffusion'] / n:.4f}  "
                  f"masked_acc {running['acc'] / n:.3f}  "
                  f"lr {optimiser.param_groups[0]['lr']:.2e}  {elapsed:.0f}s",
                  flush=True)
            running = {"total": 0.0, "diffusion": 0.0, "acc": 0.0, "n": 0}
        if is_main and args.eval_every and step % args.eval_every == 0:
            for name, split in (("train", train_split), ("val", val_split)):
                if split is None:
                    continue
                mean, bands = evaluate(split)
                detail = "  ".join(f"{band} {value:.4f}" for band, value in bands.items())
                print(f"  eval {name:5s} diffusion {mean:.4f}  "
                      f"(by noise: {detail})", flush=True)
        if args.save_every and step % args.save_every == 0:
            save_checkpoint(step)

    save_checkpoint(start_step + args.steps)
    if is_main:
        print(f"saved checkpoint to {args.out}")

    # ---- sample ------------------------------------------------------------
    if is_main and codec is not None and args.prompt:
        prompt_ids = codec.encode(args.prompt)
        for name, sampler_model in [("model", model), ("ema", ema_model)]:
            # Too short to be worth recompiling for the sampler's shapes.
            with (torch.compiler.set_stance("force_eager") if args.compile
                  else contextlib.nullcontext()):
                ids = generate(
                    sampler_model, prompt_ids,
                    max_new_tokens=args.sample_tokens,
                    steps_per_block=args.sample_steps,
                    temperature=0.9, seed=args.seed,
                    context_len=context_len,
                )
            text = codec.decode(ids.tolist())
            print(f"\n--- sample ({name}, {args.sample_steps} steps/block) ---\n{text}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
