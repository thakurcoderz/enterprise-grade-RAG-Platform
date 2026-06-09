"""Indexing service: chunk → embed → upsert, producing chunks for the metadata store.

This is the integration point wired into the ingestion pipeline as its ``chunker``
callback. For each persisted document it:

1. splits the text into :class:`~rag.chunking.semantic.ChunkSpan` s,
2. embeds them in a batch via the :class:`EmbeddingProvider`,
3. upserts dense vectors (+ denormalized filter metadata) into the :class:`VectorStore`
   under the document's tenant namespace,
4. returns :class:`~rag.domain.models.Chunk` rows (stamped with ``embedding_version``)
   for the pipeline to persist in Postgres.

Vector ids equal chunk ids, so Postgres and the vector store stay in lockstep. The chunk
text is stored in metadata so retrieval can return content without a second DB round-trip.
"""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.domain.models import Chunk, Document
from rag.observability.logging import get_logger
from rag.providers.base import EmbeddingProvider, MetadataValue, VectorRecord, VectorStore
from rag.providers.sparse import SparseEncoder

_logger = get_logger("embedding.indexing")


def namespace_for(tenant_id: str) -> str:
    """Vector-store namespace for a tenant (isolates multi-tenant data)."""
    return tenant_id


class IndexingService:
    def __init__(
        self,
        chunker: SemanticChunker,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        *,
        sparse_encoder: SparseEncoder | None = None,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._store = vector_store
        self._sparse = sparse_encoder

    @property
    def embedding_version(self) -> str:
        """Embedding model/version stamped onto chunks (used by re-index migrations)."""
        return self._embedder.version

    async def index_document(self, doc: Document) -> list[Chunk]:
        spans = self._chunker.split(doc.text)
        if not spans:
            return []

        texts = [s.text for s in spans]
        vectors = await self._embedder.embed(texts)
        sparse = self._sparse.encode_documents(texts) if self._sparse is not None else None
        version = self._embedder.version
        meta = doc.metadata

        chunks: list[Chunk] = []
        records: list[VectorRecord] = []
        for i, (span, values) in enumerate(zip(spans, vectors, strict=True)):
            chunk = Chunk(
                document_id=doc.document_id,
                version_id=doc.version_id,
                ordinal=span.ordinal,
                text=span.text,
                embedding_version=version,
                metadata=meta,
            )
            chunks.append(chunk)
            records.append(
                VectorRecord(
                    id=chunk.chunk_id,
                    values=values,
                    metadata=self._chunk_metadata(chunk),
                    sparse_values=sparse[i] if sparse is not None else None,
                )
            )

        await self._store.upsert(records, namespace=namespace_for(meta.tenant_id))
        _logger.info(
            "indexed_document",
            document_id=doc.document_id,
            version_id=doc.version_id,
            chunks=len(chunks),
            embedding_version=version,
        )
        return chunks

    @staticmethod
    def _chunk_metadata(chunk: Chunk) -> dict[str, MetadataValue]:
        """Denormalized, filterable metadata stored alongside the vector."""
        m = chunk.metadata
        return {
            "document_id": chunk.document_id,
            "version_id": chunk.version_id,
            "ordinal": chunk.ordinal,
            "text": chunk.text,
            "source": str(m.source),
            # Provenance for citations (Pinecone rejects null, so default to "").
            "source_uri": m.source_uri or "",
            "tenant_id": m.tenant_id,
            "trust_score": m.trust_score,
            "access_policy": list(m.access_policy),
            # Precomputed so the access filter can match "public" without "empty list" ops.
            "access_public": len(m.access_policy) == 0,
            "created_at": m.created_at.isoformat(),
            "updated_at": m.updated_at.isoformat(),
            "embedding_version": chunk.embedding_version or "",
        }
