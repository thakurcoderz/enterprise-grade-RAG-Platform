"""Reranking layer (PRD §4.5).

A cross-encoder rescoring of the top-K hybrid candidates sharpens relevance precision
before generation. The real :class:`CrossEncoderReranker` uses ``sentence-transformers``
(lazy import, optional heavy dependency); :class:`IdentityReranker` preserves retrieval
order and is the default fallback when no model is configured (and is used in tests).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from rag.domain.models import RetrievedChunk
from rag.observability.logging import get_logger

_logger = get_logger("providers.reranker")


class Reranker(ABC):
    @abstractmethod
    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]:
        """Return the top_n candidates reordered by relevance to the query."""


class IdentityReranker(Reranker):
    """No-op reranker: keeps retrieval order, just truncates to top_n."""

    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]:
        return list(candidates[:top_n])


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranker (e.g. ``cross-encoder/ms-marco-MiniLM-L-6-v2``)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            _logger.info("loading_cross_encoder", model=self._model_name)
            self._model = CrossEncoder(self._model_name)
        return self._model

    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        import asyncio

        model = self._load()
        pairs = [(query, c.chunk.text) for c in candidates]
        # Inference is CPU/GPU-bound and synchronous; run off the event loop.
        scores = await asyncio.to_thread(model.predict, pairs)

        rescored = [
            c.model_copy(update={"rerank_score": float(s), "score": float(s)})
            for c, s in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda c: c.score, reverse=True)
        return rescored[:top_n]
