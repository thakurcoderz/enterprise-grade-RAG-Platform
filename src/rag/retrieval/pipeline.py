"""End-to-end RAG query pipeline (PRD §3).

Orchestrates: hybrid retrieve → rerank → **confidence gate** → constrained generate →
assemble a cited :class:`Answer`. The confidence engine scores the reranked evidence; if it
falls below ``confidence_threshold`` the pipeline returns a fallback answer with guidance
instead of generating, so weakly-grounded queries never produce a hallucinated response.
An empty retrieval or an "insufficient evidence" generation also yields a safe fallback.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.confidence.scorer import ConfidenceScorer
from rag.config import RetrievalSettings
from rag.domain.models import Answer
from rag.generation.fallback import low_confidence_answer, no_results_answer
from rag.generation.generator import ConstrainedGenerator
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
        *,
        confidence_scorer: ConfidenceScorer | None = None,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._generator = generator
        self._settings = settings
        self._confidence = confidence_scorer or ConfidenceScorer()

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
            return no_results_answer(query, trace_id=trace_id)

        reranked = await self._reranker.rerank(
            query, retrieved, top_n=self._settings.rerank_top_n
        )

        # Confidence gate: decline rather than risk an ungrounded answer.
        confidence = self._confidence.score(reranked)
        if confidence.value < self._settings.confidence_threshold:
            _logger.info(
                "low_confidence_fallback",
                tenant_id=tenant_id,
                confidence=round(confidence.value, 3),
                threshold=self._settings.confidence_threshold,
            )
            return low_confidence_answer(query, confidence, trace_id=trace_id)

        generation = await self._generator.generate(query, reranked)
        is_fallback = generation.is_insufficient or not generation.is_grounded
        _logger.info(
            "answered",
            tenant_id=tenant_id,
            retrieved=len(retrieved),
            reranked=len(reranked),
            confidence=round(confidence.value, 3),
            citations=len(generation.validation.citations),
            fallback=is_fallback,
        )
        return Answer(
            query=query,
            text=generation.text,
            citations=generation.validation.citations,
            confidence=confidence,
            is_fallback=is_fallback,
            trace_id=trace_id,
        )
