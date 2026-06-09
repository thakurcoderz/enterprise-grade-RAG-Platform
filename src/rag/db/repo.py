"""Repository for persisting documents, versions, and chunks.

Encapsulates the dedup + versioning rules so the ingestion pipeline stays declarative:

* Same ``(tenant_id, source_uri)`` + same ``content_hash`` → **idempotent no-op**.
* Same document, different hash → **new version** (version_number incremented).
* New ``source_uri`` → **new document** + first version.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import ChunkRow, DocumentRow, DocumentVersionRow
from rag.domain.models import Chunk, Document, DocumentMetadata, SourceType


class IngestStatus(StrEnum):
    CREATED = "created"  # new document + first version
    NEW_VERSION = "new_version"  # existing document, changed content
    UNCHANGED = "unchanged"  # idempotent: identical content already stored


@dataclass(slots=True)
class IngestOutcome:
    status: IngestStatus
    document_id: str
    version_id: str
    version_number: int


class DocumentRepository:
    """Async repository over the documents/versions/chunks tables."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_source(self, tenant_id: str, source_uri: str) -> DocumentRow | None:
        stmt = select(DocumentRow).where(
            DocumentRow.tenant_id == tenant_id,
            DocumentRow.source_uri == source_uri,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def upsert_document(self, doc: Document) -> IngestOutcome:
        """Insert a new document/version, or return UNCHANGED if content is identical.

        Does not commit; the caller controls the transaction boundary.
        """
        meta = doc.metadata
        existing: DocumentRow | None = None
        if meta.source_uri is not None:
            existing = await self.get_by_source(meta.tenant_id, meta.source_uri)

        if existing is None:
            row = DocumentRow(
                document_id=doc.document_id,
                tenant_id=meta.tenant_id,
                source=str(meta.source),
                source_uri=meta.source_uri,
                title=doc.title,
                author=meta.author,
                trust_score=meta.trust_score,
                access_policy=list(meta.access_policy),
                extra=dict(meta.extra),
                current_version_id=doc.version_id,
            )
            self._session.add(row)
            version = self._add_version(
                doc.document_id,
                doc.version_id,
                version_number=1,
                content_hash=doc.content_hash,
                text=doc.text,
            )
            await self._session.flush()
            return IngestOutcome(
                IngestStatus.CREATED, row.document_id, version.version_id, version.version_number
            )

        # Document exists: check whether this exact content is already stored.
        dup = await self._find_version_by_hash(existing.document_id, doc.content_hash)
        if dup is not None:
            return IngestOutcome(
                IngestStatus.UNCHANGED, existing.document_id, dup.version_id, dup.version_number
            )

        next_number = await self._next_version_number(existing.document_id)
        version = self._add_version(
            existing.document_id,
            doc.version_id,
            version_number=next_number,
            content_hash=doc.content_hash,
            text=doc.text,
        )
        # Refresh mutable provenance + advance the current version pointer.
        existing.current_version_id = doc.version_id
        existing.title = doc.title
        existing.author = meta.author
        existing.trust_score = meta.trust_score
        existing.access_policy = list(meta.access_policy)
        existing.extra = dict(meta.extra)
        await self._session.flush()
        return IngestOutcome(
            IngestStatus.NEW_VERSION,
            existing.document_id,
            version.version_id,
            version.version_number,
        )

    async def add_chunks(self, chunks: list[Chunk]) -> int:
        """Persist chunk rows. Returns the number inserted."""
        self._session.add_all(
            ChunkRow(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                version_id=c.version_id,
                ordinal=c.ordinal,
                text=c.text,
                embedding_version=c.embedding_version,
            )
            for c in chunks
        )
        await self._session.flush()
        return len(chunks)

    async def count_documents(self, tenant_id: str | None = None) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(DocumentRow)
        if tenant_id is not None:
            stmt = stmt.where(DocumentRow.tenant_id == tenant_id)
        return int((await self._session.execute(stmt)).scalar_one())

    async def list_current_documents(
        self, *, tenant_id: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Document]:
        """Reconstruct domain :class:`Document` objects from each doc's *current* version.

        Used by the re-index/migration flow to re-embed the live corpus under a new
        embedding model. Documents without a current version are skipped.
        """
        stmt = select(DocumentRow, DocumentVersionRow).join(
            DocumentVersionRow,
            DocumentRow.current_version_id == DocumentVersionRow.version_id,
        )
        if tenant_id is not None:
            stmt = stmt.where(DocumentRow.tenant_id == tenant_id)
        stmt = stmt.order_by(DocumentRow.created_at).offset(offset)
        if limit is not None:
            stmt = stmt.limit(limit)

        documents: list[Document] = []
        for row, version in (await self._session.execute(stmt)).all():
            documents.append(
                Document(
                    document_id=row.document_id,
                    version_id=version.version_id,
                    title=row.title,
                    text=version.text,
                    content_hash=version.content_hash,
                    metadata=DocumentMetadata(
                        source=SourceType(row.source),
                        source_uri=row.source_uri,
                        author=row.author,
                        trust_score=row.trust_score,
                        access_policy=list(row.access_policy),
                        tenant_id=row.tenant_id,
                        extra=dict(row.extra),
                    ),
                )
            )
        return documents

    # -- internals ---------------------------------------------------------

    def _add_version(
        self,
        document_id: str,
        version_id: str,
        *,
        version_number: int,
        content_hash: str,
        text: str,
    ) -> DocumentVersionRow:
        version = DocumentVersionRow(
            version_id=version_id,
            document_id=document_id,
            version_number=version_number,
            content_hash=content_hash,
            text=text,
        )
        self._session.add(version)
        return version

    async def _find_version_by_hash(
        self, document_id: str, content_hash: str
    ) -> DocumentVersionRow | None:
        stmt = select(DocumentVersionRow).where(
            DocumentVersionRow.document_id == document_id,
            DocumentVersionRow.content_hash == content_hash,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def _next_version_number(self, document_id: str) -> int:
        from sqlalchemy import func

        stmt = select(func.coalesce(func.max(DocumentVersionRow.version_number), 0)).where(
            DocumentVersionRow.document_id == document_id
        )
        return int((await self._session.execute(stmt)).scalar_one()) + 1
