"""OpenRouter client — OpenAI-compatible chat completions and embeddings.

A single async ``httpx`` client backs both capabilities. Requests retry with exponential
backoff on transient errors (timeouts, connection errors, 429/5xx). The client implements
both :class:`EmbeddingProvider` and :class:`LLMProvider` so retrieval and generation can
share one configured instance.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from types import TracebackType
from typing import Any, cast

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from rag.config import OpenRouterSettings
from rag.observability.logging import get_logger
from rag.providers.base import EmbeddingProvider, LLMProvider

_logger = get_logger("providers.openrouter")

# Embeddings are sent in sub-batches to stay within request-size limits.
_EMBED_BATCH_SIZE = 96


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class OpenRouterClient(EmbeddingProvider, LLMProvider):
    def __init__(
        self, settings: OpenRouterSettings, *, client: httpx.AsyncClient | None = None
    ) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.base_url.rstrip("/"),
            timeout=settings.timeout_seconds,
            headers={
                "Authorization": f"Bearer {settings.api_key}",
                # Optional attribution headers recommended by OpenRouter.
                "HTTP-Referer": "https://github.com/rag-platform",
                "X-Title": "Enterprise RAG Platform",
            },
        )

    async def __aenter__(self) -> OpenRouterClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # -- EmbeddingProvider -------------------------------------------------

    @property
    def dim(self) -> int:
        return self._settings.embedding_dim

    @property
    def version(self) -> str:
        return self._settings.embedding_model

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = list(texts[start : start + _EMBED_BATCH_SIZE])
            out.extend(await self._embed_batch(batch))
        return out

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, object] = {"model": self._settings.embedding_model, "input": batch}
        data = await self._post("/embeddings", payload)
        # Preserve request order via each item's index.
        items = sorted(data["data"], key=lambda d: d["index"])
        return [item["embedding"] for item in items]

    # -- LLMProvider -------------------------------------------------------

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict[str, object] = {
            "model": self._settings.generation_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        data = await self._post("/chat/completions", payload)
        return str(data["choices"][0]["message"]["content"])

    async def complete_stream(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, object] = {
            "model": self._settings.generation_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # No mid-stream retry: a partial stream can't be safely resumed. We connect once
        # and surface failures to the caller, which decides how to recover.
        async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = obj["choices"][0]["delta"].get("content")
                if delta:
                    yield delta

    # -- transport ---------------------------------------------------------

    async def _post(self, path: str, payload: dict[str, object]) -> dict[str, Any]:
        @retry(
            retry=retry_if_exception(_is_retryable),
            wait=wait_exponential(multiplier=0.5, max=8),
            stop=stop_after_attempt(self._settings.max_retries),
            reraise=True,
        )
        async def _do() -> dict[str, Any]:
            resp = await self._client.post(path, json=payload)
            resp.raise_for_status()
            return cast(dict[str, Any], resp.json())

        return await _do()
