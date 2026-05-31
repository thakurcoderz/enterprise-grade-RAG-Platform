"""Opt-in live test against the real OpenRouter API.

Reads credentials from the environment / ``.env`` via :func:`rag.config.get_settings`.
Skips automatically when the key is missing or still a placeholder, so the default test
run never makes network calls. Run explicitly with::

    pytest -m live
"""

from __future__ import annotations

import pytest

from rag.config import get_settings
from rag.providers.openrouter import OpenRouterClient

pytestmark = pytest.mark.live


def _has_real_key() -> bool:
    key = get_settings().openrouter.api_key
    return bool(key) and "..." not in key and len(key) > 16


@pytest.mark.skipif(not _has_real_key(), reason="No real OpenRouter API key in .env")
async def test_live_embeddings_roundtrip() -> None:
    settings = get_settings()
    async with OpenRouterClient(settings.openrouter) as client:
        vectors = await client.embed(["enterprise retrieval augmented generation", "timeout"])
    assert len(vectors) == 2
    assert len(vectors[0]) == settings.openrouter.embedding_dim
    assert all(isinstance(x, float) for x in vectors[0])
