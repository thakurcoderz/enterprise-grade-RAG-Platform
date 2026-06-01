"""Ingestion pipeline: load → normalize → dedupe → persist.

Drives a :class:`~rag.ingestion.sources.base.Source` to completion, normalizing
and hashing each document, dropping in-batch exact duplicates, and persisting documents +
immutable versions through :class:`~rag.db.repo.DocumentRepository`. Each source
document is committed in its own transaction so a single bad file can't roll back a batch.

Chunking + embedding (Phase 2) plug in via the optional ``chunker`` callback, which turns
a persisted :class:`Document` into chunks to store. In Phase 1 the pipeline persists
documents/versions only.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.caching import bump_corpus_version
from rag.db.repo import DocumentRepository, IngestStatus
from rag.domain.models import Chunk, Document, DocumentMetadata
from rag.ingestion.dedupe import ExactDeduplicator
from rag.ingestion.normalize import compute_content_hash, normalize_text
from rag.ingestion.sources.base import RawDocument, Source
from rag.observability.logging import get_logger
from rag.providers.cache import Cache

_logger = get_logger("ingestion.pipeline")

# A chunker turns a freshly-persisted document into chunks to store (Phase 2).
Chunker = Callable[[Document], Awaitable[list[Chunk]]]


@dataclass(slots=True)
class IngestionResult:
    created: int = 0
    new_versions: int = 0
    unchanged: int = 0
    batch_duplicates: int = 0
    chunks_written: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return self.created + self.new_versions + self.unchanged + self.batch_duplicates


class IngestionPipeline:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        chunker: Chunker | None = None,
        cache: Cache | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._chunker = chunker
        self._cache = cache

    async def ingest(self, source: Source) -> IngestionResult:
        result = IngestionResult()
        deduper = ExactDeduplicator()
        # Tenants whose corpus changed, so we can invalidate their cached answers once.
        dirty_tenants: set[str] = set()

        async for raw in source.load():
            doc = self._to_document(raw)
            if deduper.is_duplicate(doc.content_hash):
                result.batch_duplicates += 1
                _logger.info("batch_duplicate_skipped", source_uri=raw.source_uri)
                continue
            try:
                if await self._persist(doc, result):
                    dirty_tenants.add(doc.metadata.tenant_id)
            except Exception as exc:  # noqa: BLE001 - isolate per-document failures
                result.errors.append(f"{raw.source_uri}: {exc}")
                _logger.warning("ingest_failed", source_uri=raw.source_uri, error=str(exc))

        await self._invalidate(dirty_tenants)

        _logger.info(
            "ingest_complete",
            created=result.created,
            new_versions=result.new_versions,
            unchanged=result.unchanged,
            batch_duplicates=result.batch_duplicates,
            chunks=result.chunks_written,
            errors=len(result.errors),
        )
        return result

    async def _persist(self, doc: Document, result: IngestionResult) -> bool:
        """Persist one document. Returns True when the corpus actually changed."""
        async with self._session_factory() as session, session.begin():
            repo = DocumentRepository(session)
            outcome = await repo.upsert_document(doc)
            if outcome.status is IngestStatus.CREATED:
                result.created += 1
            elif outcome.status is IngestStatus.NEW_VERSION:
                result.new_versions += 1
            else:  # UNCHANGED
                result.unchanged += 1
                return False

            if self._chunker is not None:
                # Align chunk ids/versions with the persisted version before storing.
                persisted = doc.model_copy(update={"version_id": outcome.version_id})
                chunks = await self._chunker(persisted)
                if chunks:
                    result.chunks_written += await repo.add_chunks(chunks)
        return True

    async def _invalidate(self, tenants: set[str]) -> None:
        """Bump the corpus version of each changed tenant to evict stale cached answers."""
        if self._cache is None:
            return
        for tenant_id in tenants:
            version = await bump_corpus_version(self._cache, tenant_id)
            _logger.info("corpus_version_bumped", tenant_id=tenant_id, version=version)

    @staticmethod
    def _to_document(raw: RawDocument) -> Document:
        text = normalize_text(raw.text)
        metadata = DocumentMetadata(
            source=raw.source,
            source_uri=raw.source_uri,
            author=raw.author,
            trust_score=raw.trust_score,
            access_policy=list(raw.access_policy),
            tenant_id=raw.tenant_id,
            extra=dict(raw.extra),
        )
        return Document(
            title=raw.title,
            text=text,
            content_hash=compute_content_hash(text),
            metadata=metadata,
        )
