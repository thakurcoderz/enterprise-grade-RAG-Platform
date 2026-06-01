"""Tests for hybrid retrieval, access filtering, and chunk reconstruction."""

from __future__ import annotations

import pytest

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.retrieval.hybrid import HybridRetriever
from tests.helpers import HashSparseEncoder


def _doc(
    text: str,
    *,
    tenant: str = "default",
    access: list[str] | None = None,
    source_uri: str | None = None,
) -> Document:
    meta = DocumentMetadata(
        source=SourceType.PLAINTEXT,
        tenant_id=tenant,
        access_policy=access or [],
        source_uri=source_uri,
    )
    return Document(text=text, content_hash=compute_content_hash(text), metadata=meta)


async def _seed(store: InMemoryVectorStore, docs: list[Document], *, sparse: bool = False) -> None:
    svc = IndexingService(
        SemanticChunker(target_tokens=64, min_tokens=4),
        HashEmbeddingProvider(dim=256),
        store,
        sparse_encoder=HashSparseEncoder() if sparse else None,
    )
    for d in docs:
        await svc.index_document(d)


def _retriever(store: InMemoryVectorStore, *, sparse: bool = False) -> HybridRetriever:
    return HybridRetriever(
        HashEmbeddingProvider(dim=256),
        store,
        RetrievalSettings(top_k=10, dense_weight=0.7),
        sparse_encoder=HashSparseEncoder() if sparse else None,
    )


async def test_retrieves_and_reconstructs_chunk() -> None:
    store = InMemoryVectorStore()
    await _seed(store, [_doc("the database deployment timed out during release")])
    hits = await _retriever(store).retrieve("why did the deployment time out?")
    assert hits
    top = hits[0]
    assert top.chunk.text  # reconstructed text present
    assert top.chunk.document_id
    assert top.chunk.metadata.source is SourceType.PLAINTEXT
    assert "dense" in top.retrievers


async def test_source_uri_round_trips_for_citations() -> None:
    store = InMemoryVectorStore()
    uri = "/Users/me/docs/aws-key-rotation.md"
    await _seed(store, [_doc("the AWS key rotation process runs in jenkins", source_uri=uri)])
    hits = await _retriever(store).retrieve("aws key rotation process")
    assert hits
    # Provenance survives index → retrieve so citations can show the (local) file path.
    assert hits[0].chunk.metadata.source_uri == uri


async def test_access_policy_filters_restricted_docs() -> None:
    store = InMemoryVectorStore()
    await _seed(
        store,
        [
            _doc("public runbook for deployment timeouts", access=[]),
            _doc("secret deployment timeout postmortem", access=["secret"]),
        ],
    )
    retriever = _retriever(store)

    # Caller without the 'secret' role sees only the public doc.
    eng = await retriever.retrieve("deployment timeout", access_roles=["eng"])
    assert all(c.chunk.metadata.access_policy == [] for c in eng)
    assert len(eng) == 1

    # Caller with the 'secret' role sees both public and restricted docs.
    privileged = await retriever.retrieve("deployment timeout", access_roles=["secret"])
    assert len(privileged) == 2

    # No role restriction (admin) sees everything.
    admin = await retriever.retrieve("deployment timeout", access_roles=None)
    assert len(admin) == 2


async def test_tenant_isolation() -> None:
    store = InMemoryVectorStore()
    await _seed(store, [_doc("tenant A doc about timeouts", tenant="A")])
    await _seed(store, [_doc("tenant B doc about timeouts", tenant="B")])
    a = await _retriever(store).retrieve("timeouts", tenant_id="A")
    assert a and all(c.chunk.metadata.tenant_id == "A" for c in a)


async def test_sparse_leg_marks_retrievers() -> None:
    store = InMemoryVectorStore()
    await _seed(store, [_doc("hybrid retrieval blends dense and sparse")], sparse=True)
    hits = await _retriever(store, sparse=True).retrieve("dense and sparse retrieval")
    assert hits
    assert set(hits[0].retrievers) == {"dense", "sparse"}


async def test_empty_query_returns_nothing() -> None:
    store = InMemoryVectorStore()
    assert await _retriever(store).retrieve("   ") == []


@pytest.mark.parametrize("roles", [["secret"], None])
async def test_restricted_doc_visible_to_privileged(roles: list[str] | None) -> None:
    store = InMemoryVectorStore()
    await _seed(store, [_doc("restricted incident notes", access=["secret"])])
    hits = await _retriever(store).retrieve("incident", access_roles=roles)
    assert len(hits) == 1
