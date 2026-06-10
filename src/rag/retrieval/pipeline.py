"""End-to-end RAG query pipeline (PRD §3).

Orchestrates: hybrid retrieve → rerank → **confidence gate** → constrained generate →
assemble a cited :class:`Answer`. The confidence engine scores the reranked evidence; if it
falls below ``confidence_threshold`` the pipeline returns a fallback answer with guidance
instead of generating, so weakly-grounded queries never produce a hallucinated response.
An empty retrieval or an "insufficient evidence" generation also yields a safe fallback.

When a :class:`~rag.providers.cache.Cache` is supplied, answers are cached under a
version-aware key (tenant + query + roles + embedding version + tenant corpus version), so a
repeated query is served without re-retrieving or re-generating, and any ingest for the
tenant bumps the corpus version and transparently invalidates prior answers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from rag.caching import corpus_version, response_cache_key
from rag.confidence.scorer import ConfidenceScorer
from rag.config import RetrievalSettings
from rag.domain.models import Answer
from rag.generation.fallback import GROUNDING_CAVEAT, low_confidence_answer, no_results_answer
from rag.generation.generator import ConstrainedGenerator, GenerationDone, TokenDelta
from rag.observability.logging import get_logger
from rag.providers.cache import Cache
from rag.providers.reranker import Reranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.stream import FinalEvent, StatusEvent, StreamEvent, TokenEvent

_logger = get_logger("retrieval.pipeline")


@dataclass(slots=True)
class RetrievalDiagnostics:
    """Why a query did (or didn't) surface evidence — for admin debugging only.

    Compares retrieval with the access filter (``visible``) against retrieval with no
    filter (``total_in_tenant``) so an operator can tell "nothing indexed" apart from
    "indexed but access-policy filtered" — the ambiguity a normal /query intentionally
    hides from end users.
    """

    query: str
    tenant_id: str
    simulated_roles: list[str] | None
    total_in_tenant: int
    visible: int
    blocked: int
    blocking_policies: list[str]
    blocked_sources: list[str]


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        generator: ConstrainedGenerator,
        settings: RetrievalSettings,
        *,
        confidence_scorer: ConfidenceScorer | None = None,
        cache: Cache | None = None,
        response_ttl_seconds: int = 900,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._generator = generator
        self._settings = settings
        self._confidence = confidence_scorer or ConfidenceScorer()
        self._cache = cache
        self._response_ttl = response_ttl_seconds

    async def answer(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        access_roles: Sequence[str] | None = None,
        trace_id: str | None = None,
    ) -> Answer:
        cache_key: str | None = None
        if self._cache is not None and query.strip():
            cache_key = response_cache_key(
                tenant_id=tenant_id,
                query=query,
                access_roles=access_roles,
                embedding_version=self._retriever.embedding_version,
                corpus_version=await corpus_version(self._cache, tenant_id),
            )
            cached = await self._cache.get_json(cache_key)
            if cached is not None:
                _logger.info("response_cache_hit", tenant_id=tenant_id)
                # The cached body is request-independent; stamp the live trace id.
                return Answer.model_validate(cached).model_copy(update={"trace_id": trace_id})

        answer = await self._answer_uncached(
            query, tenant_id=tenant_id, access_roles=access_roles, trace_id=trace_id
        )

        if self._cache is not None and cache_key is not None:
            await self._cache.set_json(
                cache_key,
                answer.model_dump(mode="json", exclude={"trace_id"}),
                ttl_seconds=self._response_ttl,
            )
        return answer

    async def _answer_uncached(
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
        if generation.is_insufficient or not generation.validation.is_valid:
            # The model declined (insufficient sentinel) or its answer still failed citation
            # validation after the corrective retry. Decline cleanly via the fallback policy
            # rather than surface a partially-grounded answer — this keeps the invariant that
            # a fallback never carries citations (a half-cited answer would otherwise leak them).
            _logger.info(
                "ungrounded_fallback",
                tenant_id=tenant_id,
                insufficient=generation.is_insufficient,
                invalid_tags=generation.validation.invalid_tags,
                uncited=len(generation.validation.uncited_sentences),
                confidence=round(confidence.value, 3),
            )
            return low_confidence_answer(query, confidence, trace_id=trace_id)

        _logger.info(
            "answered",
            tenant_id=tenant_id,
            retrieved=len(retrieved),
            reranked=len(reranked),
            confidence=round(confidence.value, 3),
            citations=len(generation.validation.citations),
        )
        return Answer(
            query=query,
            text=generation.text,
            citations=generation.validation.citations,
            confidence=confidence,
            is_fallback=False,
            trace_id=trace_id,
        )

    async def answer_stream(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        access_roles: Sequence[str] | None = None,
        trace_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Streamed answer: retrieve → rerank → confidence gate → live generation.

        Hard-declines (no evidence / below threshold) emit a fallback ``FinalEvent`` with no
        token events. Otherwise the live generation streams as ``TokenEvent``s; a grounded
        answer that fails citation validation keeps its text with :data:`GROUNDING_CAVEAT`
        appended rather than being discarded. Streamed turns are not cached.
        """
        yield StatusEvent("retrieving")
        retrieved = await self._retriever.retrieve(
            query, tenant_id=tenant_id, top_k=self._settings.top_k, access_roles=access_roles
        )
        if not retrieved:
            _logger.info("no_results", tenant_id=tenant_id)
            yield FinalEvent(no_results_answer(query, trace_id=trace_id))
            return

        yield StatusEvent("reranking")
        reranked = await self._reranker.rerank(
            query, retrieved, top_n=self._settings.rerank_top_n
        )
        confidence = self._confidence.score(reranked)
        if confidence.value < self._settings.confidence_threshold:
            _logger.info(
                "low_confidence_fallback",
                tenant_id=tenant_id,
                confidence=round(confidence.value, 3),
                threshold=self._settings.confidence_threshold,
            )
            yield FinalEvent(low_confidence_answer(query, confidence, trace_id=trace_id))
            return

        yield StatusEvent("generating")
        done: GenerationDone | None = None
        async for ev in self._generator.generate_stream(query, reranked):
            if isinstance(ev, TokenDelta):
                yield TokenEvent(ev.delta)
            else:
                done = ev
        assert done is not None  # generate_stream always ends with GenerationDone

        if done.is_insufficient:
            # The model itself declined — treat as a hard decline (no citations leaked).
            _logger.info("insufficient_generation", tenant_id=tenant_id)
            yield FinalEvent(low_confidence_answer(query, confidence, trace_id=trace_id))
            return

        text = done.text
        if done.needs_caveat:
            _logger.info(
                "grounding_caveat",
                tenant_id=tenant_id,
                invalid_tags=done.validation.invalid_tags,
                uncited=len(done.validation.uncited_sentences),
            )
            text = f"{text}\n\n{GROUNDING_CAVEAT}"

        _logger.info(
            "answered_stream",
            tenant_id=tenant_id,
            retrieved=len(retrieved),
            reranked=len(reranked),
            confidence=round(confidence.value, 3),
            citations=len(done.validation.citations),
            caveat=done.needs_caveat,
        )
        yield FinalEvent(
            Answer(
                query=query,
                text=text,
                citations=done.validation.citations,
                confidence=confidence,
                is_fallback=False,
                trace_id=trace_id,
            )
        )

    async def diagnose_retrieval(
        self,
        query: str,
        *,
        tenant_id: str,
        simulate_roles: Sequence[str] | None,
    ) -> RetrievalDiagnostics:
        """Admin diagnostic: how many chunks match the tenant vs. are visible to ``simulate_roles``.

        Runs retrieval once unfiltered (everything in the tenant) and once with the access
        filter for the given roles, then reports the gap and the access policies that block
        the difference. Used to explain an empty /query result.
        """
        k = self._settings.top_k
        unfiltered = await self._retriever.retrieve(
            query, tenant_id=tenant_id, top_k=k, access_roles=None
        )
        visible = await self._retriever.retrieve(
            query, tenant_id=tenant_id, top_k=k, access_roles=simulate_roles
        )
        visible_ids = {r.chunk.chunk_id for r in visible}
        blocked = [r for r in unfiltered if r.chunk.chunk_id not in visible_ids]
        blocking_policies = sorted(
            {p for r in blocked for p in r.chunk.metadata.access_policy}
        )
        blocked_sources = sorted(
            {r.chunk.metadata.source_uri for r in blocked if r.chunk.metadata.source_uri}
        )
        return RetrievalDiagnostics(
            query=query,
            tenant_id=tenant_id,
            simulated_roles=list(simulate_roles) if simulate_roles is not None else None,
            total_in_tenant=len(unfiltered),
            visible=len(visible),
            blocked=len(blocked),
            blocking_policies=blocking_policies,
            blocked_sources=blocked_sources,
        )
