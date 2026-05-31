"""In-memory provider fakes for tests and local development.

* :class:`HashEmbeddingProvider` — deterministic bag-of-words hashing embeddings. Not
  semantically meaningful, but documents sharing tokens score higher, so retrieval
  ordering is testable without any external API.
* :class:`InMemoryVectorStore` — dot-product search with a small metadata-filter matcher
  (equality, list membership, ``$in``/``$eq``/``$ne``) mirroring the subset of Pinecone
  filter syntax the platform uses.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from rag.providers.base import (
    EmbeddingProvider,
    Filter,
    MetadataValue,
    ScoredVector,
    SparseVector,
    VectorRecord,
    VectorStore,
)

_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dim: int = 256, *, version: str = "hash-test-v1") -> None:
        self._dim = dim
        self._version = version

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def version(self) -> str:
        return self._version

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big")
            vec[h % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _matches(stored: dict[str, MetadataValue], flt: Filter) -> bool:
    for key, cond in flt.items():
        if key == "$or":
            if not any(_matches(stored, sub) for sub in cond):
                return False
            continue
        if key == "$and":
            if not all(_matches(stored, sub) for sub in cond):
                return False
            continue
        value = stored.get(key)
        if isinstance(cond, dict):
            for op, operand in cond.items():
                if op == "$in" and not _in(value, operand):
                    return False
                if op == "$eq" and value != operand:
                    return False
                if op == "$ne" and value == operand:
                    return False
        elif isinstance(value, list):
            if cond not in value:
                return False
        elif value != cond:
            return False
    return True


def _in(value: object, operand: object) -> bool:
    options = operand if isinstance(operand, (list, tuple, set)) else [operand]
    if isinstance(value, list):
        return any(v in options for v in value)
    return value in options


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        # namespace -> id -> record
        self._data: dict[str, dict[str, VectorRecord]] = {}

    async def ensure_index(self) -> None:  # no-op for the in-memory store
        return None

    async def upsert(self, records: Sequence[VectorRecord], *, namespace: str = "") -> int:
        ns = self._data.setdefault(namespace, {})
        for r in records:
            ns[r.id] = r
        return len(records)

    async def query(
        self,
        values: list[float],
        *,
        top_k: int,
        namespace: str = "",
        metadata_filter: Filter | None = None,
        sparse_values: SparseVector | None = None,
    ) -> list[ScoredVector]:
        ns = self._data.get(namespace, {})
        sparse_map: dict[int, float] = (
            dict(zip(sparse_values.indices, sparse_values.values, strict=True))
            if sparse_values
            else {}
        )
        scored: list[ScoredVector] = []
        for record in ns.values():
            if metadata_filter and not _matches(record.metadata, metadata_filter):
                continue
            score = _dot(values, record.values)
            if sparse_map and record.sparse_values is not None:
                score += sum(
                    sparse_map.get(i, 0.0) * v
                    for i, v in zip(
                        record.sparse_values.indices, record.sparse_values.values, strict=True
                    )
                )
            scored.append(ScoredVector(id=record.id, score=score, metadata=dict(record.metadata)))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]

    async def delete(self, ids: Sequence[str], *, namespace: str = "") -> None:
        ns = self._data.get(namespace, {})
        for i in ids:
            ns.pop(i, None)
