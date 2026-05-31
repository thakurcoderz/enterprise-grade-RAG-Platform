"""End-to-end RAG query pipeline (PRD §3).

Orchestrates: hybrid retrieve → rerank → constrained generate → assemble a cited
:class:`Answer`. Confidence scoring and the low-confidence fallback policy are layered in
in Phase 4; here, an empty retrieval or an "insufficient evidence" generation already
produces a safe fallback answer rather than a hallucinated one.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.config import RetrievalSettings
from rag.domain.models import Answer
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.observability.logging import get_logger
from rag.providers.reranker import Reranker
from rag.retrieval.hybrid import HybridRetriever

_logger = get_logger("retrieval.pipeline")


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        generator: ConstrainedGenerator,
        settings: RetrievalSettings,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._generator = generator
        self._settings = settings

    async def answer(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        access_roles: Sequence[str] | None = None,
        trace_id: str | None = None,
    ) -> Answer:
        retrieved = await self._retriever.retrieve(
            query, tenant_id=tenant_id, top_k=self._settings.top_k, access_roles=access_roles
        )
        if not retrieved:
            _logger.info("no_results", tenant_id=tenant_id)
            return self._fallback(query, trace_id)

        reranked = await self._reranker.rerank(
            query, retrieved, top_n=self._settings.rerank_top_n
        )
        generation = await self._generator.generate(query, reranked)

        is_fallback = generation.is_insufficient or not generation.is_grounded
        _logger.info(
            "answered",
            tenant_id=tenant_id,
            retrieved=len(retrieved),
            reranked=len(reranked),
            citations=len(generation.validation.citations),
            fallback=is_fallback,
        )
        return Answer(
            query=query,
            text=generation.text,
            citations=generation.validation.citations,
            is_fallback=is_fallback,
            trace_id=trace_id,
        )

    @staticmethod
    def _fallback(query: str, trace_id: str | None) -> Answer:
        return Answer(
            query=query, text=INSUFFICIENT_EVIDENCE, is_fallback=True, trace_id=trace_id
        )
