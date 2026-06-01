"""Version-aware cache keys (PRD §4.7).

The final-response cache must never outlive the data it summarizes. Rather than tracking
which answers touched which documents, each tenant carries a monotonic **corpus version**
counter in the cache; ingestion bumps it on any write, and response keys fold it in. A bump
therefore makes every prior answer for that tenant unreachable — invalidation without scans.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.providers.cache import Cache, stable_hash

_CORPUS_VERSION_PREFIX = "corpusver"


def _corpus_version_key(tenant_id: str) -> str:
    return f"{_CORPUS_VERSION_PREFIX}:{tenant_id}"


async def corpus_version(cache: Cache, tenant_id: str) -> int:
    """Current corpus version for a tenant (0 until the first ingest bumps it)."""
    raw = await cache.get(_corpus_version_key(tenant_id))
    return int(raw) if raw is not None else 0


async def bump_corpus_version(cache: Cache, tenant_id: str) -> int:
    """Advance a tenant's corpus version, invalidating its cached responses."""
    return await cache.incr(_corpus_version_key(tenant_id))


def response_cache_key(
    *,
    tenant_id: str,
    query: str,
    access_roles: Sequence[str] | None,
    embedding_version: str,
    corpus_version: int,
) -> str:
    """Key a cached answer by tenant, normalized query, caller permissions, and versions."""
    # ``None`` roles (admin/no restriction) must not collide with an explicit role set.
    roles = "*" if access_roles is None else ",".join(sorted(access_roles))
    digest = stable_hash(query.strip().lower(), roles)
    return f"resp:{tenant_id}:cv{corpus_version}:{embedding_version}:{digest}"
