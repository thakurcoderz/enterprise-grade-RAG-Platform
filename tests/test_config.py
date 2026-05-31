"""Tests for environment-driven settings."""

from __future__ import annotations

import pytest

from ragplatform.config import Settings


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.env == "development"
    assert s.openrouter.base_url.endswith("/api/v1")
    assert s.pinecone.metric == "dotproduct"
    assert 0.0 <= s.retrieval.dense_weight <= 1.0


def test_nested_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_OPENROUTER__API_KEY", "sk-or-test")
    monkeypatch.setenv("RAG_OPENROUTER__EMBEDDING_DIM", "1024")
    monkeypatch.setenv("RAG_RETRIEVAL__DENSE_WEIGHT", "0.55")
    s = Settings(_env_file=None)
    assert s.openrouter.api_key == "sk-or-test"
    assert s.openrouter.embedding_dim == 1024
    assert s.retrieval.dense_weight == pytest.approx(0.55)


def test_dense_weight_bounds() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, retrieval={"dense_weight": 1.5})
