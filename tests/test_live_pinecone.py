"""Opt-in live end-to-end test: OpenRouter embeddings → Pinecone upsert → query.

Validates the real :class:`PineconeVectorStore` against a live index using credentials
from ``.env``. Uses a dedicated namespace and deletes its vectors afterward so it never
pollutes application data. Skips unless both OpenRouter and Pinecone keys look real.

    pytest -m live
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from rag.config import get_settings
from rag.providers.base import ScoredVector, VectorRecord
from rag.providers.openrouter import OpenRouterClient
from rag.providers.pinecone_store import PineconeVectorStore

pytestmark = pytest.mark.live


def _real(key: str) -> bool:
    return bool(key) and "..." not in key and len(key) > 16


def _keys_ready() -> bool:
    s = get_settings()
    return _real(s.openrouter.api_key) and _real(s.pinecone.api_key)


@pytest.mark.skipif(not _keys_ready(), reason="Real OpenRouter+Pinecone keys not in .env")
async def test_live_embed_upsert_query_roundtrip() -> None:
    settings = get_settings()
    namespace = f"pytest-live-{uuid.uuid4().hex[:8]}"
    docs = {
        "live-db": "The database connection timed out during the production deployment.",
        "live-cook": "A recipe for slow-cooked tomato pasta with fresh basil.",
        "live-net": "Network packet loss caused intermittent API gateway failures.",
    }

    embedder = OpenRouterClient(settings.openrouter)
    store = PineconeVectorStore(settings.pinecone, dimension=settings.openrouter.embedding_dim)
    try:
        await store.ensure_index()
        vectors = await embedder.embed(list(docs.values()))
        await store.upsert(
            [
                VectorRecord(id=doc_id, values=vec, metadata={"text": text})
                for (doc_id, text), vec in zip(docs.items(), vectors, strict=True)
            ],
            namespace=namespace,
        )

        query_vec = await embedder.embed_query("why did the deployment fail with a timeout?")
        # Serverless upserts are eventually consistent; poll until vectors are queryable.
        hits: list[ScoredVector] = []
        for _ in range(15):
            hits = await store.query(query_vec, top_k=3, namespace=namespace)
            if hits:
                break
            await asyncio.sleep(1)

        assert hits, "expected at least one hit"
        assert hits[0].id == "live-db"
        assert hits[0].metadata.get("text")
    finally:
        await store.delete(list(docs.keys()), namespace=namespace)
        await embedder.aclose()
        await store.aclose()
