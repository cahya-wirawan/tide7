"""Train a byte-level BPE tokenizer and encode a corpus for ``train.py --token-file``.

By default the corpus is shards of FineWeb-Edu's 10B-token sample, downloaded
one at a time and deleted once encoded, so the disk holds at most one shard
(2.15 GB) besides the output.  Each shard is about 0.7B GPT-2 tokens.

    python prepare_bpe.py --shards 3                     # ~2B tokens, ~4-5 GB
    python prepare_bpe.py --parquet a.parquet b.parquet  # local files instead

Writes to ``--out-dir``:
  tokenizer.json   the tokenizer (load with tokenizers.Tokenizer.from_file)
  tokens.bin       all documents as one uint16 stream, each followed by <|endoftext|>
  meta.json        vocabulary size, separator id, token and byte counts

Then train with, for example:

    python train.py --token-file data/fineweb-edu-bpe16k/tokens.bin --vocab-size 16384 ...

``train.py`` holds out the end of the stream for validation; the sample's
documents are in random order, so the end is an ordinary slice of it.

Tokenizer choices: byte-level, so any text can be encoded with no unknown
token; digits split one per token, so numbers do not fill the vocabulary;
no random segmentation, since tokens decoded in parallel should split words
the same way every time.  Needs ``tokenizers<1`` (1.0 has no Python training
yet) and ``pyarrow``.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

SAMPLE_URL = ("https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"
              "sample/10BT/{index:03d}_00000.parquet")
SAMPLE_SHARDS = 14
EOT = "<|endoftext|>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", type=Path, default=Path("data/fineweb-edu-bpe16k"))
    p.add_argument("--shards", type=int, default=3,
                   help=f"FineWeb-Edu sample-10BT shards to download (1-{SAMPLE_SHARDS})")
    p.add_argument("--parquet", type=Path, nargs="+", default=None,
                   help="local parquet files with a 'text' column, instead of downloading")
    p.add_argument("--vocab-size", type=int, default=16384,
                   help="including the 256 byte tokens and <|endoftext|>; at most 65535 (uint16)")
    p.add_argument("--tokenizer-docs", type=int, default=200_000,
                   help="documents from the first shard used to train the tokenizer")
    p.add_argument("--batch-docs", type=int, default=2048)
    p.add_argument("--keep-shards", action="store_true",
                   help="keep downloaded shards instead of deleting them once encoded")
    return p.parse_args()


def texts(path: Path, batch_docs: int, limit: int | None = None):
    """Yield lists of document texts from a parquet file."""
    import pyarrow.parquet as pq

    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_docs, columns=["text"]):
        docs = batch.column(0).to_pylist()
        if limit is not None:
            docs = docs[:limit - seen]
        seen += len(docs)
        yield docs
        if limit is not None and seen >= limit:
            return


def download(index: int, folder: Path) -> Path:
    target = folder / f"{index:03d}_00000.parquet"
    if target.exists():
        return target
    partial = target.with_suffix(".part")
    url = SAMPLE_URL.format(index=index)
    print(f"downloading {url}", flush=True)
    start = time.time()
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        while chunk := response.read(1 << 22):
            out.write(chunk)
    partial.rename(target)
    print(f"  {target.stat().st_size / 1e9:.2f} GB in {time.time() - start:.0f}s", flush=True)
    return target


def train_tokenizer(first: Path, vocab_size: int, docs: int, batch_docs: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE())
    # Digits first; ByteLevel last, where newer tokenizers versions require it.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    start = time.time()
    tokenizer.train_from_iterator(texts(first, batch_docs, limit=docs), trainer=trainer)
    print(f"tokenizer: {tokenizer.get_vocab_size()} tokens from {docs:,} documents "
          f"in {time.time() - start:.0f}s", flush=True)
    return tokenizer


def main() -> None:
    args = parse_args()
    if not 257 < args.vocab_size <= 65535:
        raise SystemExit("--vocab-size must be in (257, 65535] for uint16 token files")
    if args.parquet is None and not 1 <= args.shards <= SAMPLE_SHARDS:
        raise SystemExit(f"--shards must be in [1, {SAMPLE_SHARDS}]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out_dir / "shards"
    sources = (list(args.parquet) if args.parquet is not None
               else list(range(args.shards)))

    def fetch(source):
        if isinstance(source, Path):
            return source
        shard_dir.mkdir(exist_ok=True)
        return download(source, shard_dir)

    first = fetch(sources[0])
    tokenizer_path = args.out_dir / "tokenizer.json"
    tokenizer = train_tokenizer(first, args.vocab_size, args.tokenizer_docs, args.batch_docs)
    tokenizer.save(str(tokenizer_path))
    eot = tokenizer.token_to_id(EOT)

    tokens_path = args.out_dir / "tokens.bin"
    total_tokens = total_bytes = total_docs = 0
    with open(tokens_path, "wb") as out:
        for i, source in enumerate(sources):
            path = first if i == 0 else fetch(source)
            start, shard_tokens = time.time(), 0
            for docs in texts(path, args.batch_docs):
                ids = []
                for encoding in tokenizer.encode_batch_fast(docs):
                    ids.extend(encoding.ids)
                    ids.append(eot)
                np.asarray(ids, dtype=np.uint16).tofile(out)
                shard_tokens += len(ids)
                total_bytes += sum(len(d.encode("utf-8")) for d in docs)
                total_docs += len(docs)
            total_tokens += shard_tokens
            print(f"{path.name}: {shard_tokens / 1e6:.0f}M tokens in {time.time() - start:.0f}s "
                  f"(total {total_tokens / 1e9:.2f}B)", flush=True)
            if not isinstance(source, Path) and not args.keep_shards:
                path.unlink()

    meta = {
        "vocab_size": tokenizer.get_vocab_size(), "eot_id": eot, "dtype": "uint16",
        "tokens": total_tokens, "documents": total_docs, "text_bytes": total_bytes,
        "bytes_per_token": total_bytes / max(1, total_tokens - total_docs),
        "sources": [str(s) if isinstance(s, Path) else SAMPLE_URL.format(index=s) for s in sources],
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {tokens_path} ({total_tokens / 1e9:.2f}B tokens, "
          f"{meta['bytes_per_token']:.2f} bytes per token) and {tokenizer_path}")


if __name__ == "__main__":
    main()
