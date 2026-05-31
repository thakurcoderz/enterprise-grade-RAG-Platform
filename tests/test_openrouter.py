"""Tests for the OpenRouter client using a mocked httpx transport (no network)."""

from __future__ import annotations

import json

import httpx
import pytest

from rag.config import OpenRouterSettings
from rag.providers.openrouter import OpenRouterClient


def _client(handler: httpx.MockTransport) -> OpenRouterClient:
    settings = OpenRouterSettings(api_key="test", max_retries=3, embedding_dim=3)
    http = httpx.AsyncClient(transport=handler, base_url=settings.base_url)
    return OpenRouterClient(settings, client=http)


async def test_embed_batches_and_preserves_order() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        # Return embeddings out of order to prove the client re-sorts by index.
        data = [
            {"index": i, "embedding": [float(i)]} for i in reversed(range(len(body["input"])))
        ]
        return httpx.Response(200, json={"data": data})

    client = _client(httpx.MockTransport(handle))
    vecs = await client.embed(["a", "b", "c"])
    assert vecs == [[0.0], [1.0], [2.0]]
    await client.aclose()


async def test_complete_returns_message_content() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json={"choices": [{"message": {"content": "grounded answer"}}]})

    client = _client(httpx.MockTransport(handle))
    text = await client.complete(system="s", user="u")
    assert text == "grounded answer"
    await client.aclose()


async def test_retries_on_500_then_succeeds() -> None:
    calls = {"n": 0}

    def handle(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": "transient"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    client = _client(httpx.MockTransport(handle))
    vecs = await client.embed(["x"])
    assert vecs == [[1.0]]
    assert calls["n"] == 2  # one retry
    await client.aclose()


async def test_non_retryable_4xx_raises() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    client = _client(httpx.MockTransport(handle))
    with pytest.raises(httpx.HTTPStatusError):
        await client.embed(["x"])
    await client.aclose()
