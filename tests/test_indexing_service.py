"""Tests for the indexing service (chunk → embed → upsert)."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService, namespace_for
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore


def _doc(text: str, *, tenant: str = "default") -> Document:
    meta = DocumentMetadata(source=SourceType.PLAINTEXT, tenant_id=tenant, access_policy=["eng"])
    return Document(text=text, content_hash=compute_content_hash(text), metadata=meta)


async def test_index_document_returns_stamped_chunks_and_upserts() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(
        SemanticChunker(target_tokens=32, overlap_ratio=0.1, min_tokens=4),
        HashEmbeddingProvider(dim=128),
        store,
    )
    text = "\n\n".join(
        f"# H{i}\n\nThe deployment step {i} timed out unexpectedly." for i in range(4)
    )
    doc = _doc(text)

    chunks = await svc.index_document(doc)

    assert len(chunks) >= 1
    assert all(c.embedding_version == "hash-test-v1" for c in chunks)
    assert all(c.document_id == doc.document_id for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))

    # Vectors upserted under the tenant namespace, retrievable by chunk id.
    hits = await store.query(
        await HashEmbeddingProvider(dim=128).embed_query("deployment timed out"),
        top_k=len(chunks),
        namespace=namespace_for("default"),
    )
    assert {h.id for h in hits} == {c.chunk_id for c in chunks}
    # Denormalized metadata travels with the vector.
    assert all(h.metadata["document_id"] == doc.document_id for h in hits)
    assert all(h.metadata["access_policy"] == ["eng"] for h in hits)


async def test_empty_document_indexes_nothing() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(), HashEmbeddingProvider(), store)
    assert await svc.index_document(_doc("   ")) == []
