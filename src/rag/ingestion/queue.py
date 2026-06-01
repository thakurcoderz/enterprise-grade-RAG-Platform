"""Queue-based asynchronous ingestion (PRD §7 / scale).

Decouples accepting documents from the expensive embed+upsert work: the API enqueues an
:class:`IngestJob` and returns immediately; one or more workers drain the queue and run the
normal :class:`~rag.ingestion.pipeline.IngestionPipeline`. This lets ingestion scale
horizontally (add workers) and absorb bursts without blocking request threads.

:class:`RedisIngestQueue` is the production backend (a Redis list); :class:`InMemoryQueue`
backs tests and single-process dev. Both serialize jobs as JSON so a worker in another
process/pod can pick them up.
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from rag.domain.models import SourceType
from rag.ingestion.pipeline import IngestionPipeline, IngestionResult
from rag.ingestion.sources import InlineSource
from rag.ingestion.sources.base import RawDocument
from rag.observability.logging import get_logger

_logger = get_logger("ingestion.queue")

_QUEUE_KEY = "ingest:jobs"


@dataclass(slots=True)
class IngestJob:
    """A unit of ingestion work: a batch of raw documents for one tenant."""

    tenant_id: str
    documents: list[RawDocument]
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_json(self) -> str:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "tenant_id": self.tenant_id,
            "documents": [
                {**asdict(d), "source": str(d.source)} for d in self.documents
            ],
        }
        return json.dumps(payload, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> IngestJob:
        data = json.loads(raw)
        documents = [
            RawDocument(
                text=d["text"],
                source=SourceType(d.get("source", SourceType.PLAINTEXT)),
                source_uri=d["source_uri"],
                title=d.get("title"),
                author=d.get("author"),
                trust_score=float(d.get("trust_score", 0.5)),
                access_policy=list(d.get("access_policy", [])),
                tenant_id=d.get("tenant_id", data["tenant_id"]),
                extra=dict(d.get("extra", {})),
            )
            for d in data["documents"]
        ]
        return cls(tenant_id=data["tenant_id"], documents=documents, job_id=data["job_id"])


class IngestQueue(ABC):
    """A durable FIFO queue of ingestion jobs."""

    @abstractmethod
    async def enqueue(self, job: IngestJob) -> str:
        """Append a job; returns its job id."""

    @abstractmethod
    async def dequeue(self, *, timeout_seconds: float = 5.0) -> IngestJob | None:
        """Pop the next job, blocking up to ``timeout_seconds`` (None if none arrived)."""

    @abstractmethod
    async def size(self) -> int: ...

    async def aclose(self) -> None:  # pragma: no cover - overridden where needed
        return None


class InMemoryQueue(IngestQueue):
    """Process-local queue for tests / single-process dev (no blocking wait)."""

    def __init__(self) -> None:
        self._items: deque[str] = deque()

    async def enqueue(self, job: IngestJob) -> str:
        self._items.append(job.to_json())
        return job.job_id

    async def dequeue(self, *, timeout_seconds: float = 5.0) -> IngestJob | None:
        if not self._items:
            return None
        return IngestJob.from_json(self._items.popleft())

    async def size(self) -> int:
        return len(self._items)


class RedisIngestQueue(IngestQueue):
    """Redis-list backed queue (LPUSH producer / BRPOP consumer)."""

    def __init__(self, url: str, *, key: str = _QUEUE_KEY) -> None:
        self._url = url
        self._key = key
        self._client: Any | None = None

    def _redis(self) -> Any:
        if self._client is None:
            import redis.asyncio as redis

            self._client = redis.from_url(self._url, decode_responses=True)
        return self._client

    async def enqueue(self, job: IngestJob) -> str:
        await self._redis().lpush(self._key, job.to_json())
        return job.job_id

    async def dequeue(self, *, timeout_seconds: float = 5.0) -> IngestJob | None:
        # BRPOP blocks up to timeout; returns (key, value) or None.
        result = await self._redis().brpop([self._key], timeout=timeout_seconds)
        if result is None:
            return None
        _key, raw = result
        return IngestJob.from_json(raw)

    async def size(self) -> int:
        return int(await self._redis().llen(self._key))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class IngestWorker:
    """Drains an :class:`IngestQueue`, running each job through the ingestion pipeline."""

    def __init__(self, queue: IngestQueue, pipeline: IngestionPipeline) -> None:
        self._queue = queue
        self._pipeline = pipeline
        self._running = False

    async def process_one(self, *, timeout_seconds: float = 5.0) -> IngestionResult | None:
        """Process a single job if one is available; returns its result (or None)."""
        job = await self._queue.dequeue(timeout_seconds=timeout_seconds)
        if job is None:
            return None
        _logger.info("ingest_job_started", job_id=job.job_id, tenant_id=job.tenant_id)
        result = await self._pipeline.ingest(InlineSource(job.documents))
        _logger.info(
            "ingest_job_done",
            job_id=job.job_id,
            created=result.created,
            chunks=result.chunks_written,
            errors=len(result.errors),
        )
        return result

    async def run(self, *, poll_timeout_seconds: float = 5.0) -> None:  # pragma: no cover
        """Run the drain loop until :meth:`stop` is called (long-running worker entrypoint)."""
        self._running = True
        while self._running:
            await self.process_one(timeout_seconds=poll_timeout_seconds)

    def stop(self) -> None:
        self._running = False
