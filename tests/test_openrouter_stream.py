"""Streaming completion: scripted double + OpenRouter SSE parsing."""

from __future__ import annotations

import httpx

from rag.config import OpenRouterSettings
from rag.providers.openrouter import OpenRouterClient
from tests.helpers import ScriptedLLM


async def test_scripted_complete_stream_reconstructs_response() -> None:
    llm = ScriptedLLM(["Hello there friend"])
    chunks = [c async for c in llm.complete_stream(system="s", user="u")]
    assert "".join(chunks) == "Hello there friend"
    assert len(chunks) > 1  # actually streamed in pieces
    assert llm.calls == [("s", "u")]


async def test_openrouter_complete_stream_parses_sse_deltas() -> None:
    body = (
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b'data: {"choices":[{"delta":{}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        import json
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    # Construct OpenRouterSettings with whatever fields it actually requires — open
    # src/rag/config.py and pass the required ones (api_key, generation_model,
    # embedding_model, embedding_dim, and any others without defaults).
    settings = OpenRouterSettings(
        api_key="k", generation_model="m", embedding_model="e", embedding_dim=8
    )
    client = httpx.AsyncClient(base_url="http://test", transport=transport)
    provider = OpenRouterClient(settings, client=client)
    out = [c async for c in provider.complete_stream(system="s", user="u")]
    assert "".join(out) == "Hello"
