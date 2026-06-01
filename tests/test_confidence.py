"""Tests for the confidence scorer and the pipeline's low-confidence fallback gate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from rag.chunking.semantic import SemanticChunker
from rag.confidence.scorer import ConfidenceScorer
from rag.config import RetrievalSettings
from rag.domain.models import Chunk, Document, DocumentMetadata, RetrievedChunk, SourceType
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from tests.helpers import ScriptedLLM


def _rc(score: float, *, trust: float = 0.5, age_days: float = 0.0) -> RetrievedChunk:
    updated = datetime.now(UTC) - timedelta(days=age_days)
    meta = DocumentMetadata(source=SourceType.PLAINTEXT, trust_score=trust, updated_at=updated)
    chunk = Chunk(document_id="d", version_id="v", ordinal=0, text="t", metadata=meta)
    return RetrievedChunk(chunk=chunk, score=score, retrievers=["dense", "sparse"])


def test_empty_is_zero_confidence() -> None:
    score = ConfidenceScorer().score([])
    assert score.value == 0.0


def test_strong_fresh_trusted_evidence_scores_high() -> None:
    chunks = [_rc(0.9, trust=0.95, age_days=1) for _ in range(3)]
    score = ConfidenceScorer().score(chunks)
    assert score.value > 0.7
    assert score.semantic_alignment > 0.8
    assert score.source_quality > 0.9
    assert score.freshness > 0.9


def test_weak_stale_low_trust_scores_low() -> None:
    chunks = [_rc(0.15, trust=0.1, age_days=3650)]
    score = ConfidenceScorer().score(chunks)
    assert score.value < 0.3
    assert score.freshness < 0.1


def test_freshness_decays_with_age() -> None:
    fresh = ConfidenceScorer().score([_rc(0.8, age_days=0)]).freshness
    stale = ConfidenceScorer().score([_rc(0.8, age_days=365)]).freshness
    assert fresh > stale


async def test_pipeline_gate_blocks_low_confidence_before_generation() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    text = "barely related note about office plants and watering schedules"
    await svc.index_document(
        Document(
            text=text,
            content_hash=compute_content_hash(text),
            metadata=DocumentMetadata(source=SourceType.PLAINTEXT),
        )
    )
    # Threshold of 1.0 guarantees the gate trips.
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=1.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    llm = ScriptedLLM(["should never be called"])
    pipeline = RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)

    answer = await pipeline.answer("what is the deployment rollback procedure?")
    assert answer.is_fallback
    assert answer.text == INSUFFICIENT_EVIDENCE
    assert answer.suggestions  # guidance provided
    assert answer.confidence is not None
    assert llm.calls == []  # generation skipped by the gate
