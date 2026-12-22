# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

TIDE-7 is a PyTorch research implementation of a blockwise masked-diffusion text model whose denoiser is a bidirectional RWKV-7-style delta-state network. `README.md` holds the design rationale, the training recipe (stages, LR, batch guidance) and known limitations.

## Commands

```bash
source .venv/bin/activate              # Python 3.12 venv managed with uv
# To recreate it (pytest is not in requirements.txt):
#   uv venv --python 3.12 .venv
#   uv pip install -r requirements.txt pytest "torch==2.12.0+cu126" \
#     --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
#   uv pip install fla-core==0.6.2   # optional: --scan-mode fla (CUDA)
#   uv pip install "tokenizers<1" pyarrow   # optional: prepare_bpe.py (tokenizers 1.0 cannot train in Python)

# Tests (run on CPU, a few seconds in total)
python tests/test_tide7.py             # all tests, no pytest needed
python -c "import sys; sys.path.insert(0,'tests'); import test_tide7 as t; t.test_generate_blockwise()"   # single test
pytest tests/test_tide7.py::test_generate_blockwise                                                       # same, if pytest is installed

# Quick end-to-end check on the built-in char corpus (use --out to avoid overwriting checkpoints/tide7.pt)
python train.py --preset tiny --steps 300 --batch-size 8 --lr 3e-3 --prompt "the tide "
python generate.py --checkpoint checkpoints/tide7.pt --prompt "the tide " --use-ema

# Long GPU runs: add --compile (about 2x faster; up to ~90 s of compiling first)
python train.py --preset mini --text-file corpus.txt --batch-size 64 --lr 1e-3 --bf16 --compile --steps 20000

# Byte-level BPE (16k, digits split) on FineWeb-Edu sample-10BT shards, streamed one at a
# time (~0.8B tokens and 1.6 GB of uint16 per shard); then train with --token-file
python prepare_bpe.py --shards 3 --out-dir data/fineweb-edu-bpe16k
python train.py --preset mini --token-file data/fineweb-edu-bpe16k/tokens.bin --vocab-size 16384 --head-rank 256 ...
python generate.py --checkpoint bpe.pt --prompt "The history of" --use-ema   # the checkpoint stores the tokenizer

# Scan benchmark; also prints max error against the sequential reference
python benchmarks/bench_scan.py [--device cuda]

# Same-size Transformer trained with train.py's arguments, and a comparison of char-level
# checkpoints (TIDE-7 or Transformer) that also tests whether older context is used
python benchmarks/transformer_baseline.py train --preset tiny --text-file corpus.txt --context-len 256 --batch-size 256 --lr 5e-4 --warmup-steps 500 --steps 10000 --out t256.pt
python benchmarks/transformer_baseline.py compare --text-file corpus.txt tide.pt:256 t256.pt:256   # PATH:CONTEXT_LEN

# Readability of generated text (real-word and distinct-word shares) for TIDE-7 or Transformer
# checkpoints on the same held-out prompts; add :CONTEXT_LEN for checkpoints that predate context_len
python benchmarks/generation_quality.py --text-file corpus.txt tide.pt t32.pt old256.pt:256
# Token checkpoints take --token-file instead (lengths in tokens; compare adds bits per byte from meta.json)
python benchmarks/transformer_baseline.py compare --token-file data/fineweb-edu-bpe16k/tokens.bin bpe.pt:256
python benchmarks/generation_quality.py --token-file data/fineweb-edu-bpe16k/tokens.bin bpe.pt bpe.pt:256:carry
```

No linter, formatter or package build is configured. Scripts import `tide7` from the repo root, so run them from there.

## Architecture

**Block-to-block flow.** The prompt or previous blocks are compressed into a list of per-layer forward states, each `(B, n_head, head_dim, head_dim)`. These are passed as `prefix_states` when denoising the next block, and `position_offset` must advance with them. Three ways of feeding context must stay equivalent:
- `Tide7.encode_states` (`model.py`): no-grad, eval mode, used by `generate`.
- `_prefix_states_with_grad` (`diffusion.py`): keeps gradients; `diffusion_loss` uses it only with the consistency loss, whose EMA teacher needs the states.
- `Tide7.forward(context=...)`, the single pass that `diffusion_loss` uses otherwise: context and block go through each layer together. It stays exact only because nothing crosses from the block into the context: the token shift stops at segment boundaries (`bounds`, with masks from `segment_ends`), the backward scan restarts at each (`reset_at`/`reset_rows`), the MoE aux loss skips the first `context_len` positions, and context positions get their own FiLM and decay noise level (t = dt = 0). `test_single_pass_matches_two_passes` checks this to float64 rounding. The single pass is 14% faster at context 32 and no faster at context 256, where the GPU work is the same.

**Carrying the state** (`--no-absolute-positions --block-local-context`, new models only; old configs load with positions and full context). By default the context is encoded as one sequence, so its backward direction sees the whole context, while generation that adds each finished block to the state can only encode block by block. With `block_local_context`, clean context is split into block-sized segments aligned to its end, each keeping its backward direction and token shift inside; `Tide7._segment_bounds` places them, for `context=` and for any `return_states` call. Encoding at once and block by block then agree exactly (`test_block_local_states_carry`), and without the position table there is no length limit, so `generate(context_len=0)` (`generate.py`'s default for such models; `generation_quality.py PATH:N:carry`) carries the state at a constant cost per block.

**Training every block** (`train.py --all-blocks`, `diffusion_loss(all_blocks=True)`, for such models). Normally only the last block of an example is a target. With block-local context everything except the forward scan stays inside a block, so `Tide7.block_states` runs a clean sequence as one row per block (`forward(chain=n)`) and links the rows in `BiDeltaTimeMix._chained`: the forward state is linear in where it starts, so scanning each row from zero and from the identity (writes off) gives its offset and transition, and n small products give the state coming into every block. All four scans get this unchanged. Every block is then denoised as its own row from that state, with its own noise level. `test_block_states_match_prefix_encoding` checks the states against encoding each prefix (float64); `test_all_blocks_loss_matches_each_block_as_target` checks the loss. Evaluation still scores only the last block.

All three use `t=0`, all positions revealed and confidence 1. Revealed tokens always have confidence 1 in training, so `generate` passes committed tokens as fully confident too. A training example is `context_len` clean tokens plus one target block; only the target is masked and supervised.

**Noise/confidence-controlled memory** spans two places. `Tide7.forward` turns `revealed` and `confidence` into a `write_gate` and `uncertainty`; `BiDeltaTimeMix.decay_alpha` combines `uncertainty` and noise level `t` into the per-channel decay. `test_noise_adaptive_decay_direction` pins the signs: higher noise means a longer horizon, higher uncertainty a shorter one.

**Four delta-scan implementations compute the same maths**, dispatched by `run_delta_scan` on `config.scan_mode`:
- `delta_scan` (`"sequential"`): the reference loop.
- `delta_scan_chunked` (`"chunked"`): the default, a WY-style triangular solve per chunk. It rescales by up to `exp(chunk_size / 2 * MAX_DECAY)`, so `chunk_size <= 32` and `MAX_DECAY = 5` together keep float32 from overflowing; don't raise either alone.
- `delta_scan_triton` (`"triton"`, `triton_scan.py`): CUDA only, power-of-two `head_dim`. Its backward pass recomputes through the chunked scan.
- `delta_scan_fla` (`"fla"`, `fla_scan.py`): CUDA only, needs `fla-core`. It maps the recurrence onto flash-linear-attention's `chunk_rwkv7` (the module docstring derives the mapping; fla's state is the transpose of ours) and runs restarts as variable-length sequences. Its matmuls are TF32, so it agrees to ~1e-3; keep its inputs float32, since in bfloat16 the decay gradient was off by up to 10%. The kernel call is excluded from `torch.compile` and the mapping is not, so the layer must hand it separate tensors, never one stacked tensor (unstacking outside the compiled graph cost ~20% of a step). Slower than chunked at context 32, faster from a few hundred tokens, and it compiles in seconds where the chunked scan's compile time grows with the number of chunks.

Any change to the recurrence, including the `reset_at` restart, must be made in all four. The CPU tests compare sequential and chunked; `test_fla_scan_matches_sequential` runs only with CUDA and fla installed; Triton is compared only by the benchmark on CUDA.

`run_delta_scan` turns autocast off, because autocast would run the scan's matmuls in half precision whatever the input dtype.

**Training speed** at short contexts is limited by launching thousands of small GPU operations per step, not by arithmetic, so prefer stacking tensors over handling them one by one. At long contexts the step is GPU-bound and the chunked scan takes about half of it (mostly small float32 matmuls and elementwise kernels; the triangular solve is ~5%). `--compile` calls `Tide7.compile_blocks`, which compiles each layer in place (only `time_mix` when there are routed experts, since routing branches on data).

**Conventions**
- `[MASK]` is id `vocab_size`: the embedding has `vocab_size + 1` rows, but the head emits `vocab_size` logits, so the mask is never predicted.
- With `logit_positions` (bool mask), `ModelOutput.logits` is flattened to `(N_selected, V)` instead of `(B, L, V)`. The loss and the sampler both rely on this.
- Zero-initialised layers (FiLM, `Wdecay2`, `self_cond_proj`, last confidence layer) are intentional.
- Every `global_every`-th layer is "global"; it differs from local layers only in its decay initialisation.

**Channel mix.** The default is "slim": shared and routed experts are `2 * d_model` wide and routed experts have no gate. `--classic-channel-mix` gives the wider original (`d_ff = 4 * d_model`, `expert_gated = True`).

**Distributed training.** `diffusion_loss` runs the model several times per backward and reads its attributes, so DDP must wrap `DiffusionLossModule(model)`, never `Tide7` itself. `find_unused_parameters=True` is required because self-conditioning and routed experts may be unused in a step. To test `torchrun` without GPUs, set `CUDA_VISIBLE_DEVICES=` (uses gloo).

**Validation.** `train.py` holds out the last `--val-fraction` (default 0.05) of the token stream and prints train and val eval losses, overall and per noise band. Two cases where the val loss is not a real held-out measure: the built-in corpus (one paragraph repeated 200 times), and resuming a checkpoint that was trained with a smaller `--val-fraction`.

**Checkpoints** are dicts with `config`, `chars` (None for token data), `model`, `ema`, `optimiser`, `step`, `context_len`, and `tokenizer` (the tokenizer's JSON for token data, taken from `--tokenizer` or a `tokenizer.json` next to the token file; else None). `tide7/codec.py`'s `Codec.from_checkpoint` turns either into text-to-ids and back, and the scripts use it for prompts and output. `--head-rank` (new models only) sets the vocabulary head's rank: the presets' small ranks (64 for `mini`) suit characters, not a 16k vocabulary. `generate.py` and `train.py --resume` rebuild the model from the saved `config` (`--preset` is ignored on resume). Always load saved configs with `Tide7Config.from_dict`, which fills in fields that older checkpoints lack. In char mode the vocabulary is derived from the text plus `--prompt`; resuming with a different vocabulary is rejected. On resume, `--steps` means additional steps and the LR schedule restarts.

## Known issues

- **The sampler does not use the confidence head.** The `diffusion.py` docstring says it does, but `generate` commits tokens by the softmax probability of the sampled token. The head is only trained, through the calibration loss.
- **Positions are only trained up to `context_len + block_size`**, because `pos` is an absolute table and training always puts the block at `[context_len, context_len + block_size)`. So `generate(context_len=...)` re-encodes the last `context_len` tokens before every block and keeps the block at those positions; `train.py` stores `context_len` in checkpoints and `generate.py` reads it, falling back to `block_size`. Without it, `generate` keeps everything in the state at absolute positions, which go untrained and must fit in `max_len`. Models trained without positions and with block-local context have neither problem (see "Carrying the state").
