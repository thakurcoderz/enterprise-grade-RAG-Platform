"""Tests for citation extraction and validation."""

from __future__ import annotations

from rag.domain.models import Chunk, DocumentMetadata, RetrievedChunk, SourceType
from rag.generation.citations import extract_tags, validate
from rag.generation.prompts import INSUFFICIENT_EVIDENCE


def _chunks(n: int) -> list[RetrievedChunk]:
    meta = DocumentMetadata(source=SourceType.PLAINTEXT)
    return [
        RetrievedChunk(
            chunk=Chunk(
                document_id=f"doc{i}", version_id="v", ordinal=i, text=f"fact {i}", metadata=meta
            ),
            score=1.0,
        )
        for i in range(n)
    ]


def test_extract_tags() -> None:
    assert extract_tags("foo [C1] bar [C3][C2]") == [1, 3, 2]


def test_valid_answer_maps_citations() -> None:
    chunks = _chunks(3)
    text = "The deployment failed due to a timeout [C1]. It was retried successfully [C2]."
    v = validate(text, chunks)
    assert v.is_valid
    assert {c.document_id for c in v.citations} == {"doc0", "doc1"}
    assert v.citations[0].label.startswith("Doc-")


def test_invalid_tag_detected() -> None:
    chunks = _chunks(2)
    v = validate("Something happened [C5].", chunks)
    assert v.invalid_tags == [5]
    assert not v.is_valid


def test_uncited_factual_sentence_detected() -> None:
    chunks = _chunks(2)
    text = "The system uses a hybrid retriever for queries. The cache was warmed [C1]."
    v = validate(text, chunks)
    assert not v.is_valid
    assert any("hybrid retriever" in s for s in v.uncited_sentences)


def test_citation_after_terminal_punctuation_is_attributed() -> None:
    # "...release. [C1]" — the tag sits after the period, so the splitter would
    # otherwise orphan it and falsely flag the sentence as uncited.
    chunks = _chunks(2)
    text = "The deployment failed because the connection pool was exhausted. [C1]"
    v = validate(text, chunks)
    assert v.is_valid
    assert v.uncited_sentences == []
    assert {c.document_id for c in v.citations} == {"doc0"}


def test_citation_leading_next_sentence_attributes_to_prior() -> None:
    # "Claim one. [C1] Claim two. [C1]" — each [C1] follows a period and leads the next
    # fragment; the *first* claim must still count as cited (real LLM citation style).
    chunks = _chunks(2)
    text = (
        "The process includes jobs one through six. [C1] "
        "Job one generates fresh AWS keys via Vault. [C1]"
    )
    v = validate(text, chunks)
    assert v.uncited_sentences == []
    assert v.is_valid


def test_insufficient_evidence_is_valid_without_citations() -> None:
    v = validate(INSUFFICIENT_EVIDENCE, _chunks(2))
    assert v.is_valid
    assert v.citations == []
