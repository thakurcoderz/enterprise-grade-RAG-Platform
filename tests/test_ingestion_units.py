"""Unit tests for dedupe and the file source (plaintext fast path, no markitdown)."""

from __future__ import annotations

from pathlib import Path

from ragplatform.domain.models import SourceType
from ragplatform.ingestion.dedupe import ExactDeduplicator
from ragplatform.ingestion.sources import FileSource


def test_exact_deduplicator() -> None:
    d = ExactDeduplicator()
    assert d.is_duplicate("h1") is False
    assert d.is_duplicate("h1") is True
    assert d.is_duplicate("h2") is False
    assert len(d) == 2


async def test_file_source_loads_plaintext_dir(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("first document", encoding="utf-8")
    (tmp_path / "b.md").write_text("# second\n\nmarkdown body", encoding="utf-8")
    (tmp_path / "ignore.bin").write_bytes(b"\x00\x01")  # unsupported ext, skipped

    docs = [d async for d in FileSource(tmp_path, trust_score=0.8, access_policy=["eng"]).load()]

    assert {d.title for d in docs} == {"a", "b"}
    assert all(d.source is SourceType.PLAINTEXT for d in docs)
    assert all(d.trust_score == 0.8 and d.access_policy == ["eng"] for d in docs)
    assert all(Path(d.source_uri).is_absolute() for d in docs)


async def test_file_source_skips_empty(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("   \n\n", encoding="utf-8")
    docs = [d async for d in FileSource(tmp_path).load()]
    assert docs == []


async def test_file_source_infers_pdf_source(tmp_path: Path) -> None:
    # Source type is inferred from extension without reading the file.
    from ragplatform.ingestion.sources.files import _infer_source

    assert _infer_source(".pdf") is SourceType.PDF
    assert _infer_source(".html") is SourceType.WEB
    assert _infer_source(".md") is SourceType.PLAINTEXT
