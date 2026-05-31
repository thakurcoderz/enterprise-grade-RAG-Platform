"""Tests for text normalization and content hashing."""

from __future__ import annotations

from ragplatform.ingestion.normalize import compute_content_hash, normalize_text


def test_normalize_unifies_newlines_and_whitespace() -> None:
    raw = "Hello\r\n  world \t\n\n\n\nfoo   bar\n"
    assert normalize_text(raw) == "Hello\n world\n\nfoo bar"


def test_hash_is_stable_across_formatting_noise() -> None:
    a = "The deployment failed.\r\n\r\n\r\nRoot cause: timeout.  "
    b = "The deployment failed.\n\nRoot cause: timeout."
    assert compute_content_hash(a) == compute_content_hash(b)


def test_hash_changes_with_content() -> None:
    assert compute_content_hash("alpha") != compute_content_hash("beta")


def test_hash_is_sha256_hex() -> None:
    h = compute_content_hash("anything")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)
