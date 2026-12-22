"""Transformer reference for TIDE-7, and a test of how much context is used.

Train a Transformer denoiser of the same parameter count with the normal
trainer (any train.py arguments work):

    python benchmarks/transformer_baseline.py train --preset tiny \
        --text-file corpus.txt --context-len 256 --batch-size 256 --lr 5e-4 \
        --warmup-steps 500 --steps 10000 --out t256.pt

It is slower to get going than TIDE-7: with small batches or --lr 3e-3 it stalls
at character frequencies (about 2.86 nats on text8).  Check the loss gets past it.

Compare checkpoints on identical held-out passages.  Each is given as
PATH:CONTEXT_LEN, with the context length it was trained with:

    python benchmarks/transformer_baseline.py compare --text-file corpus.txt \
        tide.pt:256 t256.pt:256
    python benchmarks/transformer_baseline.py compare \
        --token-file data/fineweb-edu-bpe16k/tokens.bin bpe.pt:256

Character checkpoints read --text-file; token checkpoints read --token-file
(the same file and tokenizer they were trained on), and with a meta.json from
prepare_bpe.py next to it the loss is also given in bits per byte.

Embeddings, time conditioning, heads, loss and data are shared with TIDE-7;
only the layers differ, and positions, which are rotary.  As in TIDE-7, context never sees the target block,
while the block sees the context and, in both directions, itself.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from tide7 import ModelOutput, Tide7, Tide7Config
from tide7.model import RMSNorm


def rotary(positions: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Rotation angles (L, head_dim / 2) for rotary position encoding."""
    exponent = torch.arange(0, head_dim, 2, device=positions.device) / head_dim
    return positions[:, None].float() * 10000.0 ** -exponent


def rotate(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class AttentionBlock(nn.Module):
    def __init__(self, d: int, n_head: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, d_ff, bias=False), nn.GELU(),
                                nn.Linear(d_ff, d, bias=False))
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, t_emb, mask, angles):
        """``t_emb``: (B, L, D), per position since context is always t=0."""
        B, L, D = x.shape
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h = self.ln1(x) * (1.0 + scale) + shift
        q, k, v = (y.view(B, L, self.n_head, -1).transpose(1, 2)
                   for y in self.Wqkv(h).chunk(3, dim=-1))
        h = F.scaled_dot_product_attention(
            rotate(q, angles), rotate(k, angles), v, attn_mask=mask)
        x = x + self.drop(self.Wo(h.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.ff(self.ln2(x)))


class TransformerDenoiser(Tide7):
    """Same interface as Tide7.  Its "states" are the context token ids, which
    are re-read together with the block on every forward (no KV cache)."""

    accepts_context = False  # it reads context and block together already

    def __init__(self, config: Tide7Config):
        super().__init__(config)
        # Match TIDE-7's size; its position table is replaced by rotary encoding.
        target = (sum(p.numel() for p in self.blocks.parameters())
                  + (self.pos.weight.numel() if self.pos is not None else 0)) / config.n_layer
        del self.pos
        d = config.d_model
        # Everything but the MLP: 4d^2 attention, FiLM, two norms.
        d_ff = round((target - 4 * d * d - (2 * d * d + 2 * d) - 2 * d) / (2 * d))
        self.blocks = nn.ModuleList(
            AttentionBlock(d, config.n_head, d_ff, config.dropout)
            for _ in range(config.n_layer)
        )
        # GPT-style init, on the scale of the embeddings (std 0.02).  PyTorch's
        # larger default drowns the token identity in the first attention
        # average, and training stalls at character frequencies.
        for block in self.blocks:
            for layer in (block.Wqkv, block.ff[0]):
                nn.init.normal_(layer.weight, std=0.02)
            for layer in (block.Wo, block.ff[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * config.n_layer) ** 0.5)

    def forward(self, x_t, t, dt=None, revealed=None, confidence=None,
                prefix_states=None, suffix_states=None, return_states=False,
                logit_positions=None, self_cond_ids=None, self_cond_conf=None,
                position_offset=0) -> ModelOutput:
        if return_states:  # context pass: nothing to compute yet
            zero = self.emb.weight.new_zeros(())
            return ModelOutput(logits=zero, confidence_logits=zero, aux_loss=zero,
                               hidden=zero, states=[x_t])
        B, L = x_t.shape
        context = prefix_states[0] if prefix_states else x_t[:, :0]
        C = context.shape[1]
        start = position_offset - C
        if start < 0 or position_offset + L > self.config.max_len:
            raise ValueError("context and block must fit in positions [0, max_len)")
        positions = torch.arange(start, position_offset + L, device=x_t.device)
        angles = rotary(positions, self.config.head_dim)
        h = self.emb(torch.cat([context, x_t], dim=1))
        if self_cond_ids is not None:
            extra = self.self_cond_proj(self.emb(self_cond_ids))
            if self_cond_conf is not None:
                extra = extra * self_cond_conf[:, :, None]
            h = h + F.pad(extra, (0, 0, C, 0))
        h = self.drop(h)
        zeros = torch.zeros_like(t)
        t_emb = torch.cat([
            self.time_emb(zeros, zeros)[:, None].expand(B, C, -1),
            self.time_emb(t, t if dt is None else dt)[:, None].expand(B, L, -1),
        ], dim=1)
        mask = torch.ones(C + L, C + L, dtype=torch.bool, device=x_t.device)
        mask[:C, C:] = False  # context must not see the block
        for block in self.blocks:
            h = block(h, t_emb, mask, angles)
        h = self.ln_out(h[:, C:])
        return ModelOutput(
            logits=self.compute_logits(h, logit_positions),
            confidence_logits=self.confidence_head(h).squeeze(-1),
            aux_loss=h.new_zeros(()), hidden=h,
        )

    @torch.no_grad()
    def encode_states(self, x, prefix_states=None, position_offset=0):
        return [torch.cat([*(prefix_states or []), x], dim=1)]


def load_model(path, device):
    """A TIDE-7 or Transformer checkpoint, in eval mode, and the checkpoint dict."""
    saved = torch.load(path, map_location=device, weights_only=False)
    is_transformer = any(".Wqkv." in key for key in saved["model"])
    config = Tide7Config.from_dict(saved["config"])
    model = (TransformerDenoiser if is_transformer else Tide7)(config).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), saved


NOISE_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


@torch.no_grad()
def passage_losses(model, context, block, batch=256):
    """Mean masked cross-entropy per passage and noise level.  The masks
    depend only on the seed, so they are identical for every model."""
    device = block.device
    columns = []
    for j, level in enumerate(NOISE_LEVELS):
        generator = torch.Generator(device).manual_seed(j)
        masked = torch.rand(block.shape, device=device, generator=generator) < level
        masked[~masked.any(1), 0] = True
        rows = []
        for s in range(0, len(block), batch):
            y, m = block[s:s + batch], masked[s:s + batch]
            t = torch.full((len(y),), level, device=device)
            out = model(torch.where(m, model.mask_id, y), t=t, dt=t,
                        prefix_states=model.encode_states(context[s:s + batch]),
                        logit_positions=m, position_offset=context.shape[1])
            ce = F.cross_entropy(out.logits.float(), y[m], reduction="none")
            rows.append(torch.zeros(len(y), device=device)
                        .index_add(0, m.nonzero()[:, 0], ce) / m.sum(1))
        columns.append(torch.cat(rows))
    return torch.stack(columns, dim=1)


def compare(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="transformer_baseline.py compare")
    parser.add_argument("checkpoints", nargs="+", metavar="PATH:CONTEXT_LEN")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--text-file", type=Path, help="for character checkpoints")
    data.add_argument("--token-file", type=Path, help="for token checkpoints")
    parser.add_argument("--token-dtype", choices=["uint16", "uint32"], default="uint16")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--passages", type=int, default=4096)
    parser.add_argument("--recent", type=int, default=32,
                        help="context characters kept when older text is swapped")
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    specs = [(path, int(n)) for path, n in
             (item.rsplit(":", 1) for item in args.checkpoints)]
    if args.text_file is not None:
        text = args.text_file.read_text(encoding="utf-8")
        text = text[len(text) - int(len(text) * args.val_fraction):]
        bytes_per_token = None
    else:
        import json

        import numpy as np

        text = np.memmap(args.token_file, dtype=np.dtype(args.token_dtype), mode="r")
        text = text[len(text) - int(len(text) * args.val_fraction):]
        meta = args.token_file.parent / "meta.json"
        bytes_per_token = (json.loads(meta.read_text())["bytes_per_token"]
                           if meta.exists() else None)
    longest = max(n for _, n in specs)

    def error(x):
        return f"{x.mean():+.4f} +- {x.std() / len(x) ** 0.5:.4f}"

    print("loss at noise " + " ".join(f"{t:5.1f}" for t in NOISE_LEVELS))
    first = None
    for path, n in specs:
        model, saved = load_model(path, device)
        config = model.config
        if bool(saved.get("chars")) != (args.text_file is not None):
            raise SystemExit(f"{path}: character checkpoints need --text-file, "
                             "token checkpoints --token-file")
        generator = torch.Generator().manual_seed(0)
        size = longest + config.block_size
        starts = torch.randint(len(text) - size, (args.passages,), generator=generator)
        if args.text_file is not None:
            stoi = {c: i for i, c in enumerate(saved["chars"])}
            ids = torch.tensor([[stoi[c] for c in text[s:s + size]]
                                for s in starts.tolist()], device=device)
        else:
            ids = torch.from_numpy(np.stack([text[s:s + size] for s in starts.tolist()])
                                   .astype(np.int64)).to(device)
        context, block = ids[:, longest - n:longest], ids[:, longest:]
        # Up to 256 passages of 256 context characters per batch; fewer when longer.
        batch = max(16, 2 ** 16 // max(n, 256))
        losses = passage_losses(model, context, block, batch)
        first = losses if first is None else first
        print(f"{path} (context {n}, {model.num_parameters():,} params)")
        print("              " + " ".join(f"{x:.3f}" for x in losses.mean(0).tolist())
              + f"  mean {losses.mean():.4f}  vs first {error((losses - first).mean(1))}"
              + (f"  ({losses.mean() / math.log(2) / bytes_per_token:.4f} bits/byte)"
                 if bytes_per_token else ""))
        if n > args.recent:
            # Keep the recent text; take everything older from another passage.
            swapped = context.clone()
            swapped[:, :-args.recent] = swapped[:, :-args.recent].roll(1, 0)
            harm = (passage_losses(model, swapped, block, batch) - losses).mean(1)
            print(f"              harm from wrong older text {error(harm)}", flush=True)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "compare"):
        raise SystemExit(__doc__)
    command, argv = sys.argv[1], sys.argv[2:]
    if command == "compare":
        return compare(argv)
    import train

    train.Tide7 = TransformerDenoiser
    sys.argv = ["train.py", *argv]
    train.main()


if __name__ == "__main__":
    main()
