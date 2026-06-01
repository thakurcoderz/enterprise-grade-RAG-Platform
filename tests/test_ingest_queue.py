"""Tests for queue-based ingestion: job serialization, in-memory queue, and the worker."""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.chunking.semantic import SemanticChunker
from rag.domain.models import SourceType
from rag.embedding.service import IndexingService
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.queue import IngestJob, IngestWorker, InMemoryQueue, RedisIngestQueue
from rag.ingestion.sources.base import RawDocument
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore


def _raw(text: str, *, tenant: str = "acme") -> RawDocument:
    return RawDocument(
        text=text, source=SourceType.PLAINTEXT, source_uri=f"wiki://{hash(text)}", tenant_id=tenant
    )


def test_ingest_job_json_round_trip() -> None:
    job = IngestJob(
        tenant_id="acme",
        documents=[_raw("alpha"), _raw("beta")],
    )
    restored = IngestJob.from_json(job.to_json())
    assert restored.job_id == job.job_id
    assert restored.tenant_id == "acme"
    assert [d.text for d in restored.documents] == ["alpha", "beta"]
    assert restored.documents[0].source is SourceType.PLAINTEXT


async def test_in_memory_queue_fifo() -> None:
    q = InMemoryQueue()
    assert await q.size() == 0
    await q.enqueue(IngestJob(tenant_id="t", documents=[_raw("one")]))
    await q.enqueue(IngestJob(tenant_id="t", documents=[_raw("two")]))
    assert await q.size() == 2
    first = await q.dequeue()
    assert first is not None and first.documents[0].text == "one"
    assert await q.dequeue(timeout_seconds=0.0) is not None
    assert await q.dequeue() is None  # drained


@pytest.mark.integration
async def test_worker_drains_queue_and_ingests(
    pg_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    store = InMemoryVectorStore()
    indexing = IndexingService(
        SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    pipeline = IngestionPipeline(pg_session_factory, chunker=indexing.index_document)

    queue = InMemoryQueue()
    await queue.enqueue(
        IngestJob(
            tenant_id="acme",
            documents=[_raw("the deployment failed due to a database timeout", tenant="acme")],
        )
    )
    worker = IngestWorker(queue, pipeline)

    result = await worker.process_one()
    assert result is not None
    assert result.created == 1
    assert result.chunks_written >= 1
    assert await queue.size() == 0
    # Nothing left → returns None rather than blocking.
    assert await worker.process_one(timeout_seconds=0.0) is None


@pytest.mark.integration
async def test_redis_queue_round_trip(redis_url: str) -> None:
    queue = RedisIngestQueue(redis_url, key=f"test:ingest:{id(object())}")
    try:
        await queue.enqueue(IngestJob(tenant_id="acme", documents=[_raw("hello world")]))
        assert await queue.size() == 1
        job = await queue.dequeue(timeout_seconds=2.0)
        assert job is not None
        assert job.documents[0].text == "hello world"
        assert await queue.size() == 0
    finally:
        await queue.aclose()
