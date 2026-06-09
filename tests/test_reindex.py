"""Integration test for embedding-version re-index/migration."""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.chunking.semantic import SemanticChunker
from rag.embedding.reindex import ReindexService
from rag.embedding.service import IndexingService
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.queue import IngestJob, IngestWorker, InMemoryQueue
from rag.ingestion.sources.base import RawDocument
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore

pytestmark = pytest.mark.integration


def _raw(text: str) -> RawDocument:
    from rag.domain.models import SourceType

    return RawDocument(
        text=text, source=SourceType.PLAINTEXT, source_uri=f"wiki://{hash(text)}", tenant_id="acme"
    )


async def test_reindex_reembeds_corpus_under_new_version(
    pg_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Ingest a small corpus under the original embedding model.
    old_store = InMemoryVectorStore()
    old_indexing = IndexingService(
        SemanticChunker(min_tokens=4),
        HashEmbeddingProvider(dim=128, version="embed-v1"),
        old_store,
    )
    pipeline = IngestionPipeline(pg_session_factory, chunker=old_indexing.index_document)
    queue = InMemoryQueue()
    for text in ("database connection pool exhausted", "load balancer health check misconfigured"):
        await queue.enqueue(IngestJob(tenant_id="acme", documents=[_raw(text)]))
    worker = IngestWorker(queue, pipeline)
    await worker.process_one()
    await worker.process_one()

    # Migrate: re-embed the stored corpus with a NEW model into a fresh index.
    new_store = InMemoryVectorStore()
    new_indexing = IndexingService(
        SemanticChunker(min_tokens=4),
        HashEmbeddingProvider(dim=256, version="embed-v2"),
        new_store,
    )
    report = await ReindexService(pg_session_factory, new_indexing).run(tenant_id="acme")

    assert report.documents == 2
    assert report.chunks >= 2
    assert report.embedding_version == "embed-v2"
    # New vectors landed in the new index, stamped with the new embedding version.
    hits = await new_indexing._store.query(  # type: ignore[attr-defined]
        await HashEmbeddingProvider(dim=256).embed_query("connection pool"),
        top_k=5,
        namespace="acme",
    )
    assert hits
    assert all(h.metadata.get("embedding_version") == "embed-v2" for h in hits)
