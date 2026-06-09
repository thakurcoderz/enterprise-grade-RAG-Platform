"""End-to-end RAG pipeline tests with fakes (retrieve → rerank → generate)."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from tests.helpers import ScriptedLLM


def _doc(text: str) -> Document:
    meta = DocumentMetadata(source=SourceType.PLAINTEXT)
    return Document(text=text, content_hash=compute_content_hash(text), metadata=meta)


async def _pipeline(
    store: InMemoryVectorStore, llm: ScriptedLLM, *, confidence_threshold: float = 0.0
) -> RagPipeline:
    # Default threshold 0 isolates generation behavior; the confidence gate is covered
    # separately in test_confidence.py.
    settings = RetrievalSettings(
        top_k=10, rerank_top_n=5, confidence_threshold=confidence_threshold
    )
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)


async def test_answer_is_grounded_and_cited() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(
        SemanticChunker(target_tokens=64, min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))

    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    pipeline = await _pipeline(store, llm)

    answer = await pipeline.answer("why did the deployment fail?", trace_id="t-1")
    assert not answer.is_fallback
    assert answer.citations
    assert "[C1]" in answer.text
    assert answer.trace_id == "t-1"


async def test_no_results_returns_fallback_without_calling_llm() -> None:
    store = InMemoryVectorStore()  # empty
    llm = ScriptedLLM(["should not be called"])
    pipeline = await _pipeline(store, llm)

    answer = await pipeline.answer("anything?")
    assert answer.is_fallback
    assert answer.text == INSUFFICIENT_EVIDENCE
    assert answer.citations == []
    assert llm.calls == []  # generation skipped entirely


async def test_insufficient_generation_marked_fallback() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("unrelated content about gardening and flowers"))

    llm = ScriptedLLM([INSUFFICIENT_EVIDENCE])
    pipeline = await _pipeline(store, llm)
    answer = await pipeline.answer("what is the capital of France?")
    assert answer.is_fallback
    assert answer.text == INSUFFICIENT_EVIDENCE


async def test_ungrounded_answer_declines_without_leaking_citations() -> None:
    # A partially-grounded answer: one valid citation plus an uncited factual sentence that
    # survives the corrective retry. The pipeline must decline cleanly rather than surface
    # the half-grounded text flagged as a fallback while still carrying citations.
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))

    ungrounded = (
        "The deployment failed due to a database timeout [C1]. "
        "There were also seventeen unrelated cascading network errors that morning."
    )
    # Same violation on the initial answer and the one corrective retry.
    llm = ScriptedLLM([ungrounded, ungrounded])
    pipeline = await _pipeline(store, llm)

    answer = await pipeline.answer("why did the deployment fail?")
    # Invariant: a fallback never carries citations and always shows the canonical message.
    assert answer.is_fallback
    assert answer.citations == []
    assert answer.text == INSUFFICIENT_EVIDENCE
