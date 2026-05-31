"""Integration tests for the ingestion pipeline + repository (real Postgres).

Verifies the Phase 1 acceptance criteria: documents + metadata persist, and re-ingesting
identical content is idempotent while changed content creates a new version.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragplatform.db.models import ChunkRow, DocumentRow, DocumentVersionRow
from ragplatform.domain.models import Chunk, Document
from ragplatform.ingestion.pipeline import IngestionPipeline
from ragplatform.ingestion.sources import FileSource

pytestmark = pytest.mark.integration

Factory = async_sessionmaker[AsyncSession]


async def _count(factory: Factory, model: type) -> int:
    async with factory() as s:
        return int((await s.execute(select(func.count()).select_from(model))).scalar_one())


async def test_ingest_persists_documents_and_metadata(
    pg_session_factory: Factory, tmp_path: Path
) -> None:
    (tmp_path / "doc1.txt").write_text("the deployment failed due to a timeout", encoding="utf-8")
    (tmp_path / "doc2.md").write_text("# guide\n\nrollback procedure", encoding="utf-8")

    pipeline = IngestionPipeline(pg_session_factory)
    result = await pipeline.ingest(
        FileSource(tmp_path, trust_score=0.9, access_policy=["eng", "ops"])
    )

    assert result.created == 2
    assert result.unchanged == 0
    assert await _count(pg_session_factory, DocumentRow) == 2
    assert await _count(pg_session_factory, DocumentVersionRow) == 2

    async with pg_session_factory() as s:
        row = (
            await s.execute(select(DocumentRow).where(DocumentRow.title == "doc1"))
        ).scalar_one()
        assert row.trust_score == pytest.approx(0.9)
        assert set(row.access_policy) == {"eng", "ops"}
        assert row.current_version_id is not None


async def test_reingest_is_idempotent(pg_session_factory: Factory, tmp_path: Path) -> None:
    (tmp_path / "doc.txt").write_text("stable content", encoding="utf-8")
    pipeline = IngestionPipeline(pg_session_factory)

    first = await pipeline.ingest(FileSource(tmp_path))
    second = await pipeline.ingest(FileSource(tmp_path))

    assert first.created == 1
    assert second.created == 0
    assert second.unchanged == 1
    # No duplicate document or version rows created on re-ingest.
    assert await _count(pg_session_factory, DocumentRow) == 1
    assert await _count(pg_session_factory, DocumentVersionRow) == 1


async def test_changed_content_creates_new_version(
    pg_session_factory: Factory, tmp_path: Path
) -> None:
    f = tmp_path / "doc.txt"
    f.write_text("version one", encoding="utf-8")
    pipeline = IngestionPipeline(pg_session_factory)
    await pipeline.ingest(FileSource(tmp_path))

    f.write_text("version two, revised", encoding="utf-8")
    result = await pipeline.ingest(FileSource(tmp_path))

    assert result.new_versions == 1
    assert await _count(pg_session_factory, DocumentRow) == 1
    assert await _count(pg_session_factory, DocumentVersionRow) == 2

    async with pg_session_factory() as s:
        numbers = (
            await s.execute(select(DocumentVersionRow.version_number).order_by(
                DocumentVersionRow.version_number
            ))
        ).scalars().all()
        assert list(numbers) == [1, 2]


async def test_chunker_callback_persists_chunks(
    pg_session_factory: Factory, tmp_path: Path
) -> None:
    (tmp_path / "doc.txt").write_text("alpha beta gamma delta", encoding="utf-8")

    async def fake_chunker(doc: Document) -> list[Chunk]:
        words = doc.text.split()
        return [
            Chunk(
                document_id=doc.document_id,
                version_id=doc.version_id,
                ordinal=i,
                text=w,
                metadata=doc.metadata,
            )
            for i, w in enumerate(words)
        ]

    pipeline = IngestionPipeline(pg_session_factory, chunker=fake_chunker)
    result = await pipeline.ingest(FileSource(tmp_path))

    assert result.created == 1
    assert result.chunks_written == 4
    assert await _count(pg_session_factory, ChunkRow) == 4

    # Chunks reference the persisted version id.
    async with pg_session_factory() as s:
        version_id = (await s.execute(select(DocumentVersionRow.version_id))).scalar_one()
        chunk_versions = (
            await s.execute(select(ChunkRow.version_id).distinct())
        ).scalars().all()
        assert chunk_versions == [version_id]
