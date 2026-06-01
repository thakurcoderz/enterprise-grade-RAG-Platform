"""Embedding-version migration / re-index (PRD §7 / scale).

When the embedding model changes, existing vectors are stale (a new model fixes a new
vector space and often new dimensionality). This service walks the live corpus from
Postgres and re-embeds each document's current version through a fresh
:class:`~rag.embedding.service.IndexingService` (built with the *new* embedder), upserting
under the new ``embedding_version``.

Re-indexing is batched and idempotent (vector ids are chunk ids), so a migration can be
resumed. For a dimensionality change, point the new ``IndexingService`` at a new index/
namespace and cut traffic over once :meth:`run` completes; same-dimension refreshes can
upsert in place.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.db.repo import DocumentRepository
from rag.embedding.service import IndexingService
from rag.observability.logging import get_logger

_logger = get_logger("embedding.reindex")


@dataclass(slots=True)
class ReindexReport:
    documents: int = 0
    chunks: int = 0
    embedding_version: str = ""


class ReindexService:
    """Re-embeds the stored corpus under a (possibly new) embedding model."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        indexing: IndexingService,
        *,
        batch_size: int = 100,
    ) -> None:
        self._session_factory = session_factory
        self._indexing = indexing
        self._batch_size = batch_size

    async def run(self, *, tenant_id: str | None = None) -> ReindexReport:
        report = ReindexReport(embedding_version=self._indexing.embedding_version)
        offset = 0
        while True:
            async with self._session_factory() as session:
                repo = DocumentRepository(session)
                batch = await repo.list_current_documents(
                    tenant_id=tenant_id, limit=self._batch_size, offset=offset
                )
            if not batch:
                break
            for doc in batch:
                chunks = await self._indexing.index_document(doc)
                report.documents += 1
                report.chunks += len(chunks)
            offset += len(batch)

        _logger.info(
            "reindex_complete",
            documents=report.documents,
            chunks=report.chunks,
            embedding_version=report.embedding_version,
            tenant_id=tenant_id,
        )
        return report
