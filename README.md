# TIDE-7 — Time-conditioned Incremental Delta-RWKV Diffusion

Complete PyTorch implementation of the TIDE-7 architecture: a novel text
diffusion model whose denoiser is a **bidirectional RWKV-7-style delta-state
network**, with the diffusion noise level and per-token confidence directly
controlling the recurrent memory.

![TIDE-7 architecture](architecture.png)

## The architecture

**Blockwise masked diffusion.** Text is generated in blocks (default 64
tokens). Inside a block, masked diffusion denoises all positions in
parallel; completed blocks are compressed into fixed-size recurrent states
that condition the next block. This gives variable-length generation,
prompt-state caching, and bounded per-step cost regardless of total length.

**Bidirectional delta-state time mixing.** Each layer runs forward and
backward scans. Per head, a matrix state `S` (key → value) is updated by:

```
S ← S · diag(α_t)                    forget (per-key-channel decay)
S ← S − erase_t · (S a_t) a_tᵀ       delta-rule erase
S ← S + write_t · v_t k_tᵀ          write current token
o_t = S r_t                          receptance readout
```

**Noise-and-confidence-controlled memory** (the novel core):

```
decay(i,c) = softplus(base_c − β_c·(t − ½) + η_c·uncertainty_i + lowrank(x_i))
α(i,c)     = exp(−decay(i,c))
write(i)   = revealed_i · confidence_i^ρ        (+ small floor for [MASK])
```

At high noise the decay shrinks, so the few revealed anchor tokens reach
far; as noise falls, horizons shorten for local correction. Masked or
low-confidence tokens barely write into the state, so placeholders never
pollute memory. `β`/`η` are learnable per channel, so the schedule is a
prior the model can override.

**Local/global hierarchy.** Three short-horizon local layers alternate with
one long-horizon global layer (18 local / 6 global in the `base` preset).

**Speed mechanisms.** Active-set denoising (committed tokens freeze and
leave the active set; easy blocks finish before the step budget), a
factorised vocabulary head evaluated **only at masked/active positions**,
sparse channel mixing (shared expert + top-1 routed experts), shortcut
(`dt`) conditioning with consistency training for 4–8 steps per block, and
self-conditioning on the previous step's predictions.

**Chunk-parallel delta scan** (`scan_mode="chunked"`, the default). The
delta recurrence is reformulated exactly so it is sequential only across
chunks (default 32 tokens): within a chunk, all token interactions are
computed as batched matmuls and the erase readouts are recovered from one
lower-triangular solve (a WY-style formulation; see the derivation in
`delta_scan_chunked`). Outputs, final state, and gradients match the
reference loop to float32 precision (~1e-6). Measured on CPU
(`benchmarks/bench_scan.py`): at a base-like shape (B=2, L=512, H=32,
Dh=64) forward is **2.6×** and forward+backward **4.8×** faster than the
sequential loop; end-to-end tiny-preset training steps went from ~1.85s to
~0.63s. An experimental fused Triton kernel (`scan_mode="triton"`, CUDA
only, state in SRAM, exact backward via chunked recomputation) is included
but not yet validated on GPU hardware.

## Repository layout

```
tide7/config.py     Tide7Config + size presets (tiny / small / base / large)
tide7/model.py      sequential + chunk-parallel delta scans, bidirectional
                    time mixing, MoE channel mixing, factorised head,
                    confidence head, state encoding
tide7/triton_scan.py  fused Triton delta-scan kernel (CUDA, experimental)
tide7/diffusion.py  training loss (diffusion + consistency + calibration)
                    and the blockwise confidence-adaptive sampler
train.py            training CLI: char-level or pre-tokenised data, EMA,
                    checkpoint/resume, eval, sampling, DDP, bf16, compile
generate.py         generation CLI from a checkpoint
benchmarks/         scan benchmark (sequential vs chunked vs Triton)
tests/              correctness tests (scan equivalence + gradients, decay
                    direction, bidirectionality, all loss terms, generation)
architecture.png    one-page architecture diagram
```

## Quick start

```bash
pip install -r requirements.txt
python tests/test_tide7.py
python train.py --preset tiny --steps 300 --batch-size 8 --lr 3e-3 --prompt "the tide "
python generate.py --checkpoint checkpoints/tide7.pt --prompt "the tide " --use-ema
```

The tiny preset trains at character level on a built-in corpus so you can
verify the full loop on CPU. It proves the pipeline learns; it does not
produce good text.

## How to train it

### Data

Two modes:

- **Character level** — `--text-file corpus.txt`. Vocabulary is the set of
  characters in the file. Good for experiments up to `small`.
- **Pre-tokenised** (recommended at scale) — tokenise your corpus offline
  with any BPE tokenizer, save token ids as a flat `uint16` (vocab < 65536)
  or `uint32` binary file, then:

```bash
python train.py --preset base --token-file train.bin --vocab-size 50257 \
    --batch-size 32 --grad-accum 4 --steps 100000 --bf16
```

Each training example is `context_len` clean context tokens (default: one
block) followed by one target block. The context is compressed into
recurrent states with gradients flowing through the encoder; only the
target block is masked and supervised. This exactly matches generation, so
there is no train/inference mismatch in how context is consumed. Increase
`--context-len` (e.g. 512) to teach longer-range state usage; cost grows
linearly in context length for the encoding pass.

### Stage 1 — masked-diffusion pretraining

Train with the default loss (diffusion + calibration + MoE aux):

```bash
torchrun --nproc_per_node=8 train.py --preset base \
    --token-file train.bin --vocab-size 50257 \
    --batch-size 16 --grad-accum 2 --steps 100000 --lr 3e-4 --bf16
```

Guidance:

- **LR**: 3e-4 for `small`, 2–3e-4 for `base`, 1.5e-4 for `large`, cosine
  decay to 10%, warmup 2% of steps, AdamW betas (0.9, 0.95), weight decay
  0.1 on matrices only (handled automatically), grad clip 1.0.
- **Batch**: aim for ≥ 256k supervised tokens/step at `base` scale
  (`batch × grad_accum × GPUs × block_size`); the trainer prints this.
- **Noise levels** are stratified per batch (each row draws `t` from a
  different slice of [0, 1]) to reduce variance of the `1/t`-weighted loss.
- **EMA** (decay 0.999) is maintained throughout; sample from EMA weights.
- **Validation**: the last 5% of the data is held out (`--val-fraction`, 0
  disables). Every `--eval-every` steps the trainer prints the diffusion loss
  on both splits, with the same fixed noise, overall and for low (`t` < 1/3),
  mid and high (`t` > 2/3) noise. A growing train/val gap means overfitting.
- Watch `masked_acc` and eval diffusion loss; both should improve steadily.
  The diffusion loss is an upper bound on negative log-likelihood per token
  (normalised by block length), so it is comparable across runs with the
  same block size.

### Stage 2 — shortcut consistency (few-step sampling)

Fine-tune from the stage-1 checkpoint with the consistency term and
self-conditioning enabled. This teaches one large denoising jump to match
the EMA teacher's prediction from a cleaner state, which is what makes
4–8 steps per block viable instead of 32+:

```bash
torchrun --nproc_per_node=8 train.py --preset base \
    --token-file train.bin --vocab-size 50257 \
    --resume checkpoints/tide7.pt --out checkpoints/tide7-stage2.pt \
    --consistency-weight 1.0 --self-cond-prob 0.5 \
    --lr 1e-4 --steps 20000 --bf16
```

Evaluate by sampling with `--sample-steps 4`, `6`, `8`, `16` and comparing
quality; pick the smallest step count that holds up for your data.

### Stage 3 (optional) — instruction / preference tuning

The same loss supports fine-tuning on prompt/response data: put the prompt
in the context portion and the response in target blocks (mask only
response tokens). For preference optimisation, diffusion-style DPO variants
apply directly to the per-token diffusion loss; that is left as an
extension point rather than baked in.

### Generation

```bash
python generate.py --checkpoint checkpoints/tide7-stage2.pt \
    --prompt-ids 464,3290 --max-new-tokens 512 \
    --steps-per-block 6 --temperature 0.9 --top-p 0.95 \
    --confidence-threshold 0.9 --use-ema
```

- `--confidence-threshold`: tokens above this confidence commit
  immediately; higher = more parallel commits per step but riskier.
- `--temperature 0` gives greedy commitment.
- Any prefix can be pinned as prompt; infilling is possible through the
  library API by fixing revealed positions inside a block.

### Library use

```python
import torch
from tide7 import Tide7, preset, diffusion_loss, generate

model = Tide7(preset("small", vocab_size=50257)).cuda()
loss = diffusion_loss(model, token_ids.cuda(), context_len=64)
loss.total.backward()

ids = generate(model, prompt_ids=[464, 3290], max_new_tokens=256,
               steps_per_block=6, temperature=0.9)
```

## Complexity

Per denoising step over a block: `O(A · D)` time-mixing/channel work where
`A` is the shrinking active set, plus `O(A · head_rank · vocab)` for the
factorised head at active positions only. Context contributes a
fixed-size state per layer (`n_head × head_dim²`), independent of total
sequence length. Generation of `L` tokens costs
`O((L / block) · steps · block · D)` — linear in `L`, with a small constant
when consistency training brings steps/block down to 4–8.

## Honest limitations

- **Scan kernels.** The default chunk-parallel scan is exact and
  autograd-friendly, but it is still composed of PyTorch ops; the fused
  Triton kernel (`scan_mode="triton"`) is included for CUDA but has not
  yet been validated on GPU hardware, and its backward recomputes with
  the chunked scan rather than a fused backward kernel. Chunk size is
  capped at 32 for numerical stability under strong decay.
- **Active-set exactness.** Committed tokens leave the active set for
  logit computation and commitment decisions; hidden states for the block
  are still recomputed each step (cheap at block size 64). Fully pruning
  frozen positions from the scan would be an approximation.
- **No pretrained weights.** Quality claims require training at scale and
  benchmarking against Transformer-denoiser diffusion (MDLM/LLaDA) and
  autoregressive RWKV at equal compute. The ablations that matter most:
  noise-adaptive decay on/off (report loss per noise band), confidence
  write-gating on/off, local/global ratio, and steps-vs-quality after
  stage 2.
- **Block-boundary effects.** Within-block bidirectionality cannot revise
  previous blocks. Smaller blocks reduce this at some speed cost;
  overlapping-block refinement is a natural extension.

## References

- Peng et al., *RWKV: Reinventing RNNs for the Transformer Era*, 2023;
  RWKV-7 ("Goose") delta-rule state updates, 2025.
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models*
  (MDLM), NeurIPS 2024.
- Nie et al., *Large Language Diffusion Models* (LLaDA), 2025.
- Arriola et al., *Block Diffusion*, 2025.
- Frans et al., *One Step Diffusion via Shortcut Models*, 2024.
