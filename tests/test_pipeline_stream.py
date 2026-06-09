"""Streaming pipeline: phases, soft-grounding caveat, hard declines."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Answer, Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.fallback import GROUNDING_CAVEAT
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from rag.retrieval.stream import FinalEvent, StatusEvent, TokenEvent
from tests.helpers import ScriptedLLM


def _doc(text: str) -> Document:
    return Document(text=text, content_hash=compute_content_hash(text),
                    metadata=DocumentMetadata(source=SourceType.PLAINTEXT))


async def _pipeline(
    store: InMemoryVectorStore, llm: ScriptedLLM, *, threshold: float = 0.0
) -> RagPipeline:
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=threshold)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)


async def _indexed() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))
    return store


async def test_answer_stream_grounded_streams_tokens_then_final() -> None:
    store = await _indexed()
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    pipeline = await _pipeline(store, llm)
    events = [
        e async for e in pipeline.answer_stream("why did the deployment fail?", trace_id="t-1")
    ]

    phases = [e.phase for e in events if isinstance(e, StatusEvent)]
    assert phases == ["retrieving", "reranking", "generating"]
    assert any(isinstance(e, TokenEvent) for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert isinstance(final, Answer)
    assert final.is_fallback is False
    assert final.citations
    assert GROUNDING_CAVEAT not in final.text


async def test_answer_stream_appends_caveat_on_weak_grounding() -> None:
    store = await _indexed()
    llm = ScriptedLLM([
        "The deployment failed due to a database timeout [C1]. "
        "There were also seventeen unrelated cascading network errors that morning."
    ])
    pipeline = await _pipeline(store, llm)
    events = [e async for e in pipeline.answer_stream("why did the deployment fail?")]
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert final.is_fallback is False
    assert final.citations
    assert final.text.endswith(GROUNDING_CAVEAT)


async def test_answer_stream_no_results_hard_declines_without_tokens() -> None:
    store = InMemoryVectorStore()  # empty
    llm = ScriptedLLM(["should not be called"])
    pipeline = await _pipeline(store, llm)
    events = [e async for e in pipeline.answer_stream("anything?")]
    assert not any(isinstance(e, TokenEvent) for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert final.is_fallback is True
    assert final.text == INSUFFICIENT_EVIDENCE
    assert llm.calls == []


async def test_answer_stream_below_threshold_hard_declines_without_tokens() -> None:
    store = await _indexed()
    llm = ScriptedLLM(["unused"])
    # threshold=1.0 is impossible to meet (confidence score is always < 1)
    pipeline = await _pipeline(store, llm, threshold=1.0)
    events = [e async for e in pipeline.answer_stream("why did the deployment fail?")]
    assert not any(isinstance(e, TokenEvent) for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert final.is_fallback is True
    assert llm.calls == []
