"""Tests for the semantic chunker."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker


def test_empty_text_yields_no_chunks() -> None:
    assert SemanticChunker().split("   \n\n  ") == []


def test_small_document_is_single_chunk() -> None:
    spans = SemanticChunker(target_tokens=512).split("A short note about timeouts.")
    assert len(spans) == 1
    assert spans[0].ordinal == 0
    assert "timeouts" in spans[0].text


def test_sections_are_packed_and_ordinals_sequential() -> None:
    text = "\n\n".join(f"# Section {i}\n\nBody paragraph for section {i}." for i in range(6))
    spans = SemanticChunker(target_tokens=40, overlap_ratio=0.1, min_tokens=8).split(text)
    assert len(spans) >= 2
    assert [s.ordinal for s in spans] == list(range(len(spans)))
    # Every chunk has content.
    assert all(s.text.strip() for s in spans)


def test_oversized_section_is_windowed_with_overlap() -> None:
    # One big section, no headings, forces token windowing.
    big = " ".join(f"word{i}" for i in range(2000))
    chunker = SemanticChunker(target_tokens=200, overlap_ratio=0.2)
    spans = chunker.split(big)
    assert len(spans) > 1
    # Each window respects the target budget (allow small tokenizer slack).
    assert all(s.token_count <= 200 + 5 for s in spans)


def test_invalid_overlap_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        SemanticChunker(overlap_ratio=1.0)
