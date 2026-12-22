"""Text to ids and back for a checkpoint: its characters, or a BPE tokenizer.

Character checkpoints store ``chars``; token checkpoints trained with a
tokenizer (``prepare_bpe.py``) store its JSON as ``tokenizer``.  The
``tokenizers`` package is imported only for the latter.
"""

from __future__ import annotations

from pathlib import Path

EOT = "<|endoftext|>"  # prepare_bpe.py's document separator


class Codec:
    def __init__(self, chars: list[str] | None = None, tokenizer=None):
        if (chars is None) == (tokenizer is None):
            raise ValueError("give exactly one of chars and tokenizer")
        self.chars = chars
        self.tokenizer = tokenizer
        self._stoi = {c: i for i, c in enumerate(chars)} if chars is not None else None

    @classmethod
    def from_checkpoint(cls, saved: dict, tokenizer_path: Path | None = None) -> Codec | None:
        """The checkpoint's codec, or the tokenizer at ``tokenizer_path``;
        None for token checkpoints without a tokenizer (ids only)."""
        if tokenizer_path is not None:
            return cls.load_tokenizer(tokenizer_path)
        if saved.get("chars"):
            return cls(chars=saved["chars"])
        if saved.get("tokenizer"):
            from tokenizers import Tokenizer

            return cls(tokenizer=Tokenizer.from_str(saved["tokenizer"]))
        return None

    @classmethod
    def load_tokenizer(cls, path: Path) -> Codec:
        from tokenizers import Tokenizer

        return cls(tokenizer=Tokenizer.from_file(str(path)))

    @property
    def is_chars(self) -> bool:
        return self.chars is not None

    @property
    def vocab_size(self) -> int:
        return len(self.chars) if self.is_chars else self.tokenizer.get_vocab_size()

    def to_json(self) -> str | None:
        """The tokenizer as stored in checkpoints (None for characters)."""
        return None if self.is_chars else self.tokenizer.to_str()

    def encode(self, text: str) -> list[int]:
        if self.is_chars:
            missing = sorted({c for c in text if c not in self._stoi})
            if missing:
                raise ValueError(f"characters not in the vocabulary: {missing}")
            return [self._stoi[c] for c in text]
        return self.tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        """Text for ``ids``; document separators are kept as <|endoftext|>."""
        if self.is_chars:
            return "".join(self.chars[i] if i < len(self.chars) else "\ufffd" for i in ids)
        return self.tokenizer.decode(ids, skip_special_tokens=False)
