"""Streaming generation: token deltas then a terminal validation result."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator, GenerationDone, TokenDelta
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from tests.helpers import ScriptedLLM


def _doc(text: str) -> Document:
    return Document(text=text, content_hash=compute_content_hash(text),
                    metadata=DocumentMetadata(source=SourceType.PLAINTEXT))


async def _chunks():
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    retrieved = await retriever.retrieve(
        "why did the deployment fail?", tenant_id="default", top_k=10
    )
    return await IdentityReranker().rerank("why did the deployment fail?", retrieved, top_n=5)


async def test_generate_stream_yields_tokens_then_valid_done() -> None:
    chunks = await _chunks()
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    gen = ConstrainedGenerator(llm)
    events = [e async for e in gen.generate_stream("why did the deployment fail?", chunks)]
    tokens = [e for e in events if isinstance(e, TokenDelta)]
    done = [e for e in events if isinstance(e, GenerationDone)]
    assert tokens and "".join(t.delta for t in tokens).strip().endswith("[C1].")
    assert len(done) == 1
    assert done[0].validation.is_valid
    assert done[0].needs_caveat is False


async def test_generate_stream_flags_caveat_on_uncited_claim() -> None:
    chunks = await _chunks()
    llm = ScriptedLLM([
        "The deployment failed due to a database timeout [C1]. "
        "There were also seventeen unrelated cascading network errors that morning."
    ])
    gen = ConstrainedGenerator(llm)
    events = [e async for e in gen.generate_stream("why did the deployment fail?", chunks)]
    done = [e for e in events if isinstance(e, GenerationDone)][0]
    assert done.needs_caveat is True
    assert done.validation.citations  # the valid [C1] is still surfaced


async def test_generate_stream_withholds_sentinel_tokens() -> None:
    """Sentinel output must produce zero TokenDeltas and is_insufficient=True on GenerationDone."""
    chunks = await _chunks()
    llm = ScriptedLLM([INSUFFICIENT_EVIDENCE])
    gen = ConstrainedGenerator(llm)
    events = [e async for e in gen.generate_stream("why did the deployment fail?", chunks)]

    tokens = [e for e in events if isinstance(e, TokenDelta)]
    done_events = [e for e in events if isinstance(e, GenerationDone)]

    # No token events must be emitted for a hard decline.
    assert tokens == [], f"Expected no TokenDelta events, got {tokens}"
    assert len(done_events) == 1
    assert done_events[0].is_insufficient is True

    # Sanity: a real answer still streams tokens (diverges from sentinel immediately).
    llm2 = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    gen2 = ConstrainedGenerator(llm2)
    events2 = [e async for e in gen2.generate_stream("why did the deployment fail?", chunks)]
    tokens2 = [e for e in events2 if isinstance(e, TokenDelta)]
    assert tokens2, "A real answer must still emit TokenDelta events"
