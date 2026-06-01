"""Opt-in LIVE end-to-end RAG test (Phase 3 acceptance).

Indexes a few documents into a throwaway namespace using the real OpenRouter embeddings +
BM25 sparse encoder + Pinecone, then runs the full pipeline (hybrid retrieve → rerank →
constrained generation via OpenRouter) and asserts a grounded, citation-backed answer.
Cleans up the namespace afterward. Skips unless real keys are present.

    pytest -m live
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from rag.chunking.semantic import SemanticChunker
from rag.config import get_settings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService, namespace_for
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.normalize import compute_content_hash
from rag.providers.openrouter import OpenRouterClient
from rag.providers.pinecone_store import PineconeVectorStore
from rag.providers.reranker import IdentityReranker
from rag.providers.sparse import BM25SparseEncoder
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline

pytestmark = pytest.mark.live


def _real(key: str) -> bool:
    return bool(key) and "..." not in key and len(key) > 16


def _keys_ready() -> bool:
    s = get_settings()
    return _real(s.openrouter.api_key) and _real(s.pinecone.api_key)


def _doc(text: str, tenant: str) -> Document:
    meta = DocumentMetadata(source=SourceType.PLAINTEXT, tenant_id=tenant)
    return Document(text=text, content_hash=compute_content_hash(text), metadata=meta)


@pytest.mark.skipif(not _keys_ready(), reason="Real OpenRouter+Pinecone keys not in .env")
async def test_live_rag_end_to_end() -> None:
    settings = get_settings()
    tenant = f"pytest-rag-{uuid.uuid4().hex[:8]}"
    corpus = [
        "Incident 4471: the checkout service deployment failed because the database "
        "connection pool was exhausted, causing request timeouts during the release.",
        "The marketing team launched a new campaign for the summer product line.",
        "Postmortem: API latency rose due to a misconfigured load balancer health check.",
    ]

    embedder = OpenRouterClient(settings.openrouter)
    store = PineconeVectorStore(settings.pinecone, dimension=settings.openrouter.embedding_dim)
    sparse = BM25SparseEncoder.default()
    chunk_ids: list[str] = []
    try:
        await store.ensure_index()
        indexer = IndexingService(SemanticChunker(), embedder, store, sparse_encoder=sparse)
        for text in corpus:
            chunks = await indexer.index_document(_doc(text, tenant))
            chunk_ids.extend(c.chunk_id for c in chunks)

        retriever = HybridRetriever(embedder, store, settings.retrieval, sparse_encoder=sparse)
        pipeline = RagPipeline(
            retriever, IdentityReranker(), ConstrainedGenerator(embedder), settings.retrieval
        )

        # Wait for serverless indexing before querying. Poll until the *relevant*
        # chunk is visible (not just any result) so partial indexing doesn't starve
        # the confidence gate and trip a spurious low-confidence fallback.
        for _ in range(20):
            hits = await retriever.retrieve(
                "Why did the checkout deployment fail?", tenant_id=tenant
            )
            if any("connection pool" in h.chunk.text.lower() for h in hits):
                break
            await asyncio.sleep(1)

        answer = await pipeline.answer(
            "Why did the checkout deployment fail?", tenant_id=tenant
        )
        assert not answer.is_fallback, f"unexpected fallback: {answer.text!r}"
        assert answer.citations, "expected at least one citation"
        assert "[C" in answer.text  # inline citation tags present
        # The grounded answer should reference the database/connection-pool cause.
        assert any(
            kw in answer.text.lower() for kw in ("database", "connection pool", "timeout")
        )
    finally:
        if chunk_ids:
            await store.delete(chunk_ids, namespace=namespace_for(tenant))
        await embedder.aclose()
        await store.aclose()
