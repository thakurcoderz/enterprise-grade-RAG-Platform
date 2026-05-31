"""Section-aware, token-windowed chunking with overlap.

Strategy (PRD §4.2):

1. Split the document into **sections** at markdown headings so chunks never straddle a
   section boundary (markitdown emits markdown, so headings are reliable structure).
2. Greedily **pack** whole sections together up to the target token budget, keeping small
   adjacent sections in one chunk to avoid fragmentation.
3. Any single section larger than the budget is split into **overlapping token windows**
   (10–20% overlap) so context is preserved across the cut.

Token counts use ``tiktoken`` (``cl100k_base`` by default); a whitespace approximation is
used only if the encoder can't be loaded, so chunking degrades gracefully offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

_HEADING = re.compile(r"^(#{1,6})[ \t]+\S", re.MULTILINE)


class _Encoder(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """A produced chunk: its text plus 0-based ordinal within the document."""

    ordinal: int
    text: str
    token_count: int


@lru_cache(maxsize=4)
def _load_encoder(name: str) -> _Encoder | None:
    try:
        import tiktoken

        return tiktoken.get_encoding(name)
    except Exception:  # pragma: no cover - offline / missing tiktoken
        return None


class SemanticChunker:
    def __init__(
        self,
        *,
        target_tokens: int = 768,
        overlap_ratio: float = 0.15,
        min_tokens: int = 64,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if not 0.0 <= overlap_ratio < 1.0:
            raise ValueError("overlap_ratio must be in [0, 1)")
        self._target = target_tokens
        self._overlap = max(1, int(target_tokens * overlap_ratio))
        self._min = min_tokens
        self._encoder = _load_encoder(encoding_name)

    # -- token helpers (encoder-backed, with whitespace fallback) ----------

    def _encode(self, text: str) -> list[int]:
        if self._encoder is not None:
            return self._encoder.encode(text)
        return list(range(len(text.split())))  # token≈word approximation

    def _count(self, text: str) -> int:
        return len(self._encode(text))

    # -- public API --------------------------------------------------------

    def split(self, text: str) -> list[ChunkSpan]:
        text = text.strip()
        if not text:
            return []
        texts: list[str] = []
        buffer: list[str] = []
        buffer_tokens = 0

        def flush() -> None:
            nonlocal buffer, buffer_tokens
            if buffer:
                texts.append("\n\n".join(buffer).strip())
                buffer = []
                buffer_tokens = 0

        for section in self._split_sections(text):
            sec_tokens = self._count(section)
            if sec_tokens > self._target:
                flush()
                texts.extend(self._window(section))
            elif buffer_tokens + sec_tokens > self._target and buffer_tokens >= self._min:
                flush()
                buffer.append(section)
                buffer_tokens = sec_tokens
            else:
                buffer.append(section)
                buffer_tokens += sec_tokens
        flush()

        return [
            ChunkSpan(ordinal=i, text=t, token_count=self._count(t))
            for i, t in enumerate(t for t in texts if t)
        ]

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _split_sections(text: str) -> list[str]:
        """Split into sections at heading lines; each heading starts a new section."""
        starts = [m.start() for m in _HEADING.finditer(text)]
        if not starts:
            return [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        # Include any preamble before the first heading.
        bounds = ([0] if starts[0] != 0 else []) + starts + [len(text)]
        sections = [text[bounds[i] : bounds[i + 1]].strip() for i in range(len(bounds) - 1)]
        return [s for s in sections if s]

    def _window(self, text: str) -> list[str]:
        """Slice an oversized section into overlapping token windows."""
        if self._encoder is None:  # word-based fallback
            words = text.split()
            step = max(1, self._target - self._overlap)
            return [
                " ".join(words[i : i + self._target])
                for i in range(0, len(words), step)
                if words[i : i + self._target]
            ]
        tokens = self._encoder.encode(text)
        step = max(1, self._target - self._overlap)
        windows = []
        for i in range(0, len(tokens), step):
            piece = tokens[i : i + self._target]
            if not piece:
                break
            windows.append(self._encoder.decode(piece).strip())
            if i + self._target >= len(tokens):
                break
        return windows
