"""Tests for the in-memory embedding provider and vector store fakes."""

from __future__ import annotations

import math

import pytest

from rag.providers.base import SparseVector, VectorRecord
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore


async def test_hash_embedding_is_deterministic_and_normalized() -> None:
    emb = HashEmbeddingProvider(dim=128)
    a, b = await emb.embed(["timeout error", "timeout error"])
    assert a == b
    assert len(a) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-6)


async def test_shared_tokens_score_higher() -> None:
    emb = HashEmbeddingProvider(dim=512)
    store = InMemoryVectorStore()
    docs = {
        "d1": "database connection timeout during deployment",
        "d2": "cooking recipes for pasta and tomato sauce",
    }
    vecs = await emb.embed(list(docs.values()))
    await store.upsert(
        [VectorRecord(id=i, values=v) for i, v in zip(docs, vecs, strict=True)]
    )
    q = await emb.embed_query("deployment timeout in the database")
    hits = await store.query(q, top_k=2)
    assert hits[0].id == "d1"
    assert hits[0].score > hits[1].score


async def test_metadata_filter_in_and_list_membership() -> None:
    store = InMemoryVectorStore()
    await store.upsert(
        [
            VectorRecord("a", [1.0, 0.0], {"tenant_id": "t1", "access_policy": ["eng"]}),
            VectorRecord("b", [1.0, 0.0], {"tenant_id": "t2", "access_policy": ["ops"]}),
            VectorRecord("c", [1.0, 0.0], {"tenant_id": "t1", "access_policy": ["ops"]}),
        ]
    )
    # Equality on a scalar field.
    hits = await store.query([1.0, 0.0], top_k=10, metadata_filter={"tenant_id": "t1"})
    assert {h.id for h in hits} == {"a", "c"}
    # List-membership: filter value must be present in the stored list field.
    hits = await store.query([1.0, 0.0], top_k=10, metadata_filter={"access_policy": "ops"})
    assert {h.id for h in hits} == {"b", "c"}
    # $in operator.
    hits = await store.query(
        [1.0, 0.0], top_k=10, metadata_filter={"tenant_id": {"$in": ["t2"]}}
    )
    assert {h.id for h in hits} == {"b"}


async def test_namespaces_isolate_data() -> None:
    store = InMemoryVectorStore()
    await store.upsert([VectorRecord("x", [1.0])], namespace="t1")
    await store.upsert([VectorRecord("y", [1.0])], namespace="t2")
    assert [h.id for h in await store.query([1.0], top_k=5, namespace="t1")] == ["x"]
    assert [h.id for h in await store.query([1.0], top_k=5, namespace="t2")] == ["y"]


async def test_top_k_limits_results() -> None:
    store = InMemoryVectorStore()
    await store.upsert([VectorRecord(str(i), [float(i)]) for i in range(10)])
    hits = await store.query([1.0], top_k=3)
    assert len(hits) == 3
    assert [h.id for h in hits] == ["9", "8", "7"]


async def test_sparse_dense_hybrid_scoring() -> None:
    store = InMemoryVectorStore()
    await store.upsert(
        [
            VectorRecord("a", [0.0], sparse_values=SparseVector([1, 2], [1.0, 1.0])),
            VectorRecord("b", [0.0], sparse_values=SparseVector([3], [1.0])),
        ]
    )
    hits = await store.query(
        [0.0], top_k=2, sparse_values=SparseVector(indices=[1], values=[5.0])
    )
    assert hits[0].id == "a"


@pytest.mark.parametrize("op,expected", [("$eq", {"a"}), ("$ne", {"b"})])
async def test_eq_ne_operators(op: str, expected: set[str]) -> None:
    store = InMemoryVectorStore()
    await store.upsert(
        [VectorRecord("a", [1.0], {"k": "v"}), VectorRecord("b", [1.0], {"k": "w"})]
    )
    hits = await store.query([1.0], top_k=10, metadata_filter={"k": {op: "v"}})
    assert {h.id for h in hits} == expected
