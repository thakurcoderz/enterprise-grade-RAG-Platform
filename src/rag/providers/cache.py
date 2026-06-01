"""Caching layer (PRD §4.7) — Redis-backed, with version-aware keys + TTL.

Two concerns live here:

* :class:`Cache` — a tiny async string KV interface (``get``/``set``/``delete``/``incr``)
  with JSON helpers, implemented by :class:`RedisCache` (production) and
  :class:`InMemoryCache` (tests / single-process dev).
* :class:`CachingEmbeddingProvider` — a decorator that memoizes embeddings. Embeddings are
  a pure function of *(model version, text)*, so the key embeds the embedding version and a
  content hash; a model change naturally misses every key rather than serving stale vectors.

Response/query caching is applied in :mod:`rag.retrieval.pipeline`, where keys also fold in
a per-tenant *corpus version* counter that ingestion bumps — so writing new documents
invalidates that tenant's cached answers without scanning keys.
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from rag.config import RedisSettings
from rag.observability.logging import get_logger
from rag.providers.base import EmbeddingProvider

_logger = get_logger("providers.cache")


def stable_hash(*parts: str) -> str:
    """A short, deterministic hash over the given parts (order-sensitive)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


class Cache(ABC):
    """Async string key/value cache with TTL and atomic counters."""

    @abstractmethod
    async def get(self, key: str) -> str | None: ...

    @abstractmethod
    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None: ...

    @abstractmethod
    async def delete(self, *keys: str) -> None: ...

    @abstractmethod
    async def incr(self, key: str) -> int:
        """Atomically increment a counter and return the new value (starts at 1)."""

    async def get_json(self, key: str) -> Any | None:
        raw = await self.get(key)
        return None if raw is None else json.loads(raw)

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        await self.set(key, json.dumps(value, separators=(",", ":")), ttl_seconds=ttl_seconds)

    async def aclose(self) -> None:  # pragma: no cover - overridden where needed
        return None


class InMemoryCache(Cache):
    """Process-local cache with real TTL semantics; for tests and single-node dev."""

    def __init__(self) -> None:
        # key -> (value, expires_at_monotonic | None)
        self._store: dict[str, tuple[str, float | None]] = {}

    def _live(self, key: str) -> str | None:
        item = self._store.get(key)
        if item is None:
            return None
        value, expires = item
        if expires is not None and expires <= time.monotonic():
            self._store.pop(key, None)
            return None
        return value

    async def get(self, key: str) -> str | None:
        return self._live(key)

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        expires = time.monotonic() + ttl_seconds if ttl_seconds else None
        self._store[key] = (value, expires)

    async def delete(self, *keys: str) -> None:
        for k in keys:
            self._store.pop(k, None)

    async def incr(self, key: str) -> int:
        current = int(self._live(key) or "0") + 1
        # Counters never expire on their own (TTL would silently reset the version).
        self._store[key] = (str(current), None)
        return current


class RedisCache(Cache):
    """Redis-backed cache (``redis.asyncio``). Connection is created lazily."""

    def __init__(self, settings: RedisSettings) -> None:
        self._settings = settings
        self._client: Any | None = None

    def _redis(self) -> Any:
        if self._client is None:
            import redis.asyncio as redis

            self._client = redis.from_url(self._settings.url, decode_responses=True)
        return self._client

    async def get(self, key: str) -> str | None:
        value = await self._redis().get(key)
        return None if value is None else str(value)

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        await self._redis().set(key, value, ex=ttl_seconds)

    async def delete(self, *keys: str) -> None:
        if keys:
            await self._redis().delete(*keys)

    async def incr(self, key: str) -> int:
        return int(await self._redis().incr(key))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class CachingEmbeddingProvider(EmbeddingProvider):
    """Memoizes embeddings per *(version, text)* in front of a real provider.

    Batch ``embed`` calls split into cache hits and misses, embedding only the misses in a
    single downstream batch and back-filling the cache, so repeated chunks/queries are free.
    """

    def __init__(self, inner: EmbeddingProvider, cache: Cache, *, ttl_seconds: int) -> None:
        self._inner = inner
        self._cache = cache
        self._ttl = ttl_seconds

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def version(self) -> str:
        return self._inner.version

    def _key(self, text: str) -> str:
        return f"emb:{self._inner.version}:{stable_hash(text)}"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        misses: list[int] = []
        for i, text in enumerate(texts):
            cached = await self._cache.get_json(self._key(text))
            if cached is None:
                misses.append(i)
            else:
                results[i] = [float(x) for x in cached]

        if misses:
            fresh = await self._inner.embed([texts[i] for i in misses])
            for i, vec in zip(misses, fresh, strict=True):
                results[i] = vec
                await self._cache.set_json(self._key(texts[i]), vec, ttl_seconds=self._ttl)

        return [vec for vec in results if vec is not None]
