"""Tests for core domain models."""

from __future__ import annotations

import pytest

from ragplatform.domain import (
    Answer,
    Chunk,
    Citation,
    ConfidenceScore,
    Document,
    DocumentMetadata,
    RetrievedChunk,
    SourceType,
)


def _meta() -> DocumentMetadata:
    return DocumentMetadata(source=SourceType.PDF, trust_score=0.9, access_policy=["eng"])


def test_document_and_chunk_roundtrip() -> None:
    doc = Document(text="hello world", content_hash="abc123", metadata=_meta())
    chunk = Chunk(
        document_id=doc.document_id,
        version_id=doc.version_id,
        ordinal=0,
        text="hello world",
        metadata=doc.metadata,
    )
    assert chunk.document_id == doc.document_id
    assert chunk.metadata.access_policy == ["eng"]
    # ids are auto-generated and unique
    assert doc.document_id != chunk.chunk_id


def test_confidence_bounds() -> None:
    with pytest.raises(ValueError):
        ConfidenceScore(
            value=1.2,
            freshness=0.5,
            source_quality=0.5,
            retriever_agreement=0.5,
            semantic_alignment=0.5,
        )


def test_answer_with_citations() -> None:
    meta = _meta()
    chunk = Chunk(
        document_id="d1", version_id="v1", ordinal=3, text="timeout occurred", metadata=meta
    )
    retrieved = RetrievedChunk(chunk=chunk, score=0.81, dense_score=0.7, retrievers=["dense"])
    answer = Answer(
        query="why did it fail?",
        text="The deployment failed due to a timeout [Doc-d1, Chunk-3].",
        citations=[
            Citation(chunk_id=chunk.chunk_id, document_id="d1", label="Doc-d1, Chunk-3")
        ],
    )
    assert retrieved.score == pytest.approx(0.81)
    assert answer.citations[0].label == "Doc-d1, Chunk-3"
    assert answer.is_fallback is False
