"""Shared test helpers: scripted LLM and a token-overlap sparse encoder fake."""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator, Sequence

from rag.providers.base import LLMProvider, SparseVector
from rag.providers.sparse import SparseEncoder

_TOKEN = re.compile(r"[a-z0-9]+")


class ScriptedLLM(LLMProvider):
    """Returns queued responses in order; records the prompts it received."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append((system, user))
        if not self._responses:
            return ""
        return self._responses.pop(0)

    async def complete_stream(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append((system, user))
        text = self._responses.pop(0) if self._responses else ""
        words = text.split(" ")
        for i, word in enumerate(words):
            # Re-attach the space we split on (except after the last word) so the stream
            # reconstructs the original text exactly.
            yield word if i == len(words) - 1 else f"{word} "


class HashSparseEncoder(SparseEncoder):
    """Deterministic sparse encoder: one index per distinct token (test-only)."""

    def _encode(self, text: str) -> SparseVector:
        idx: dict[int, float] = {}
        for tok in _TOKEN.findall(text.lower()):
            i = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "big") % 100000
            idx[i] = idx.get(i, 0.0) + 1.0
        return SparseVector(indices=list(idx), values=list(idx.values()))

    def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self._encode(t) for t in texts]

    def encode_query(self, text: str) -> SparseVector:
        return self._encode(text)
