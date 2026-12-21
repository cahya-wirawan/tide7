"""Configuration for TIDE-7.

TIDE-7 = Time-conditioned Incremental Delta-RWKV Diffusion.

The architecture in one paragraph: text is generated in fixed-size blocks.
Inside a block, a bidirectional RWKV-7-style delta-state network denoises a
masked canvas in a few parallel steps; completed blocks are compressed into
fixed-size recurrent states that condition the next block.  The diffusion
noise level and per-token confidence directly control the RWKV decay and
state-writing gates, so revealed "anchor" tokens broadcast far at high
noise while masked placeholders barely write into memory at all.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Tide7Config:
    # Vocabulary.  Token id ``vocab_size`` is reserved internally for [MASK];
    # user token ids must lie in [0, vocab_size).
    vocab_size: int = 50257
    d_model: int = 2048
    n_layer: int = 24
    n_head: int = 32
    head_dim: int = 64  # d_model must equal n_head * head_dim

    # Blockwise diffusion geometry.
    block_size: int = 64        # tokens denoised in parallel per block
    max_len: int = 8192         # positional table size (block-local positions
                                # only need block_size; larger values allow
                                # full-canvas infilling forwards)

    # Layer pattern: every ``global_every``-th layer is a long-horizon
    # "global" layer, the rest are short-horizon "local" layers.
    global_every: int = 4
    local_decay_init: float = 1.2    # softplus^-1 scale; larger = shorter horizon
    global_decay_init: float = -0.5  # smaller = longer horizon

    # Noise-and-confidence memory control.
    nad_init: float = 0.7        # initial strength of noise-adaptive decay
    mask_write_floor: float = 0.02   # how strongly [MASK] writes into state
    confidence_power: float = 1.0    # rho in write = revealed * conf^rho

    # Channel mixing / MoE.
    # The "classic" mix is d_ff = 4 * d_model with expert_gated = True.
    d_ff: int | None = None          # shared expert; defaults to 2 * d_model
    num_experts: int = 8             # routed experts (top-1); 0 = dense only
    expert_d_ff: int | None = None   # routed experts; defaults to 2 * d_model
    expert_gated: bool = False       # give routed experts their own Wr gate
    moe_aux_weight: float = 0.01

    # Factorised vocabulary head: d_model -> head_rank -> vocab_size.
    head_rank: int = 512

    dropout: float = 0.0
    # Low-rank data-dependent decay projection rank (RWKV-7 style).
    decay_rank: int = 32

    # Delta-scan implementation:
    #   "chunked"    chunk-parallel scan (default; exact, autograd-friendly,
    #                sequential only across chunks, matmuls within a chunk)
    #   "sequential" reference per-token loop (slowest, simplest)
    #   "triton"     fused Triton kernel, CUDA only (experimental; backward
    #                recomputes with the chunked scan)
    #   "fla"        flash-linear-attention's chunked RWKV-7 kernel, CUDA
    #                only, needs fla-core; fastest from a few hundred tokens,
    #                accurate to ~1e-3 (TF32).  Ignores chunk_size.
    scan_mode: str = "chunked"

    # Absolute position table (max_len entries).  Without it the scan alone
    # orders the tokens and there is no length limit.
    absolute_positions: bool = True
    # Encode clean context in block-sized segments whose backward direction
    # and token shift stay inside them, as when generation carries the state
    # from block to block; see Tide7.forward.
    block_local_context: bool = False
    chunk_size: int = 32  # tokens per chunk; capped at 32 for numerical
                          # stability under strong decay (see model.py)

    def __post_init__(self) -> None:
        if self.d_model != self.n_head * self.head_dim:
            raise ValueError(
                f"d_model ({self.d_model}) must equal n_head * head_dim "
                f"({self.n_head} * {self.head_dim} = {self.n_head * self.head_dim})"
            )
        if self.d_ff is None:
            self.d_ff = 2 * self.d_model
        if self.expert_d_ff is None:
            self.expert_d_ff = 2 * self.d_model
        if self.scan_mode not in ("chunked", "sequential", "triton", "fla"):
            raise ValueError(f"unknown scan_mode {self.scan_mode!r}")
        if not 1 <= self.chunk_size <= 32:
            raise ValueError("chunk_size must be in [1, 32] for numerical stability")

    @property
    def mask_id(self) -> int:
        return self.vocab_size

    def is_global_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_every == 0

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Tide7Config":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data: dict) -> "Tide7Config":
        """Build from a saved config (checkpoint or JSON).  Configs saved
        before ``expert_gated`` existed always had gated routed experts."""
        known = {f.name for f in fields(cls)}
        return cls(**{"expert_gated": True,
                      **{k: v for k, v in data.items() if k in known}})


def preset(name: str, vocab_size: int) -> Tide7Config:
    """Named size presets.  ``base`` is the configuration from the diagram."""
    presets = {
        # For smoke tests / CPU demos.
        "tiny": dict(d_model=128, n_layer=4, n_head=4, head_dim=32,
                     block_size=32, max_len=512, num_experts=0,
                     head_rank=64, decay_rank=8),
        # ~14M params at character level; 20k steps take 1-3 h on an RTX 3090.
        "mini": dict(d_model=384, n_layer=6, n_head=6, head_dim=64,
                     block_size=32, max_len=512, num_experts=0,
                     head_rank=64, decay_rank=16),
        # ~220M params at character level, ~270M at vocab 50k.
        "small": dict(d_model=768, n_layer=12, n_head=12, head_dim=64,
                      block_size=64, max_len=4096, num_experts=4,
                      head_rank=256, decay_rank=16),
        # The diagram configuration: d=2048, 24 layers (18 local / 6 global).
        "base": dict(d_model=2048, n_layer=24, n_head=32, head_dim=64,
                     block_size=64, max_len=8192, num_experts=8,
                     head_rank=512, decay_rank=32),
        # Wider/deeper variant for multi-GPU training.
        "large": dict(d_model=3072, n_layer=32, n_head=48, head_dim=64,
                      block_size=64, max_len=16384, num_experts=16,
                      head_rank=768, decay_rank=32),
    }
    if name not in presets:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(presets)}")
    return Tide7Config(vocab_size=vocab_size, **presets[name])
