"""Ingestion worker entrypoint (scale-out).

Runs as a separate process/pod from the API: it builds the same provider stack via the
composition root, then drains the Redis ingestion queue, running each job through the
ingestion pipeline. Scale throughput by running more replicas (the Redis list is the shared
work queue).

    python -m rag.worker
"""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

from rag.bootstrap import AppContext
from rag.config import get_settings
from rag.ingestion.queue import IngestWorker, RedisIngestQueue
from rag.observability.logging import configure_logging, get_logger


def _safe_url(url: str) -> str:
    """Strip any credentials from a connection URL before logging."""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.hostname or ''}:{parsed.port or ''}{parsed.path}"


async def _run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.env != "development")
    logger = get_logger("worker")

    context = await AppContext.create(settings)
    queue = RedisIngestQueue(settings.redis.url)
    worker = IngestWorker(queue, context.ingestion_pipeline)
    logger.info("worker_started", redis=_safe_url(settings.redis.url))
    try:
        await worker.run()
    finally:
        await queue.aclose()
        await context.aclose()
        logger.info("worker_stopped")


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
