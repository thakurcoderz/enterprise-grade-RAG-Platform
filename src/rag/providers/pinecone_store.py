"""Pinecone-backed vector store (serverless, async).

Implements :class:`VectorStore` over Pinecone's async SDK. The index is created on first
use with the ``dotproduct`` metric so the same index serves dense-only search now and
sparse-dense hybrid search in Phase 3. Multi-tenancy uses Pinecone **namespaces**.

Requires the ``retrieval`` extra and a ``RAG_PINECONE__API_KEY``; the ``pinecone`` import
is lazy so the rest of the platform runs without it. Live behavior is exercised by
opt-in integration tests (skipped without credentials); unit tests use the in-memory fake.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag.config import PineconeSettings
from rag.observability.logging import get_logger
from rag.providers.base import (
    Metadata,
    ScoredVector,
    SparseVector,
    VectorRecord,
    VectorStore,
)

_logger = get_logger("providers.pinecone")

_UPSERT_BATCH_SIZE = 100


class PineconeVectorStore(VectorStore):
    def __init__(self, settings: PineconeSettings, *, dimension: int) -> None:
        self._settings = settings
        self._dimension = dimension
        self._pc: Any = None
        self._index: Any = None

    async def _client(self) -> Any:
        # PineconeAsyncio is an async context manager that lazily opens its aiohttp
        # session in __aenter__; enter it manually so the client stays open for the
        # lifetime of the store (closed in aclose()).
        if self._pc is None:
            from pinecone import PineconeAsyncio

            pc = PineconeAsyncio(api_key=self._settings.api_key)
            await pc.__aenter__()
            self._pc = pc
        return self._pc

    async def ensure_index(self) -> None:
        from pinecone import ServerlessSpec

        pc = await self._client()
        if not await pc.has_index(self._settings.index_name):
            _logger.info("creating_index", name=self._settings.index_name, dim=self._dimension)
            await pc.create_index(
                name=self._settings.index_name,
                dimension=self._dimension,
                metric=self._settings.metric,
                spec=ServerlessSpec(cloud=self._settings.cloud, region=self._settings.region),
            )
        if self._index is None:
            desc = await pc.describe_index(self._settings.index_name)
            index = pc.IndexAsyncio(host=desc.host)
            await index.__aenter__()
            self._index = index

    async def _ensure_ready(self) -> Any:
        if self._index is None:
            await self.ensure_index()
        return self._index

    async def upsert(self, records: Sequence[VectorRecord], *, namespace: str = "") -> int:
        index = await self._ensure_ready()
        total = 0
        for start in range(0, len(records), _UPSERT_BATCH_SIZE):
            batch = records[start : start + _UPSERT_BATCH_SIZE]
            await index.upsert(
                vectors=[self._to_pinecone(r) for r in batch], namespace=namespace
            )
            total += len(batch)
        return total

    async def query(
        self,
        values: list[float],
        *,
        top_k: int,
        namespace: str = "",
        metadata_filter: Metadata | None = None,
        sparse_values: SparseVector | None = None,
    ) -> list[ScoredVector]:
        index = await self._ensure_ready()
        kwargs: dict[str, Any] = {
            "vector": values,
            "top_k": top_k,
            "namespace": namespace,
            "include_metadata": True,
        }
        if metadata_filter:
            kwargs["filter"] = dict(metadata_filter)
        if sparse_values is not None:
            kwargs["sparse_vector"] = {
                "indices": sparse_values.indices,
                "values": sparse_values.values,
            }
        result = await index.query(**kwargs)
        hits = [
            ScoredVector(
                id=m["id"],
                score=float(m["score"]),
                metadata=dict(m.get("metadata") or {}),
            )
            for m in result["matches"]
        ]
        # Don't rely on backend ordering — sort best-first. For dotproduct/cosine
        # (the metrics this platform uses) higher scores are more relevant.
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    async def delete(self, ids: Sequence[str], *, namespace: str = "") -> None:
        index = await self._ensure_ready()
        await index.delete(ids=list(ids), namespace=namespace)

    async def aclose(self) -> None:
        if self._index is not None:
            await self._index.__aexit__(None, None, None)
            self._index = None
        if self._pc is not None:
            await self._pc.__aexit__(None, None, None)
            self._pc = None

    @staticmethod
    def _to_pinecone(record: VectorRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": record.id,
            "values": record.values,
            "metadata": dict(record.metadata),
        }
        if record.sparse_values is not None:
            payload["sparse_values"] = {
                "indices": record.sparse_values.indices,
                "values": record.sparse_values.values,
            }
        return payload
