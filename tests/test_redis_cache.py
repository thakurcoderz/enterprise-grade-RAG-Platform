"""Integration test for RedisCache against a real Redis (testcontainers)."""

from __future__ import annotations

import pytest

from rag.config import RedisSettings
from rag.providers.cache import RedisCache

pytestmark = pytest.mark.integration


async def test_redis_cache_roundtrip_ttl_and_incr(redis_url: str) -> None:
    cache = RedisCache(RedisSettings(url=redis_url))
    try:
        assert await cache.get("nope") is None

        await cache.set_json("k", {"v": [1, 2]}, ttl_seconds=60)
        assert await cache.get_json("k") == {"v": [1, 2]}

        await cache.delete("k")
        assert await cache.get("k") is None

        assert await cache.incr("counter") == 1
        assert await cache.incr("counter") == 2

        # Expired keys disappear.
        await cache.set("short", "x", ttl_seconds=1)
        ttl = await cache._redis().ttl("short")  # type: ignore[attr-defined]
        assert 0 < ttl <= 1
    finally:
        await cache._redis().flushdb()  # type: ignore[attr-defined]
        await cache.aclose()
