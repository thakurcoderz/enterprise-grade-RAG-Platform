"""Hybrid (dense + sparse) retrieval over the vector store (PRD §4.3).

Runs one Pinecone query carrying both a dense embedding and a BM25 sparse vector. Their
relative influence is set by ``dense_weight`` (alpha) via convex scaling — dense values
times alpha, sparse values times (1 - alpha) — which is Pinecone's recommended way to
blend the two legs. Document-level access control is enforced *at query time* with a
metadata filter, so unauthorized chunks never reach generation.

Hits are mapped back to :class:`RetrievedChunk` by reconstructing the chunk from the
metadata denormalized onto each vector at index time (no second datastore round-trip).
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.config import RetrievalSettings
from rag.domain.models import Chunk, DocumentMetadata, RetrievedChunk, SourceType
from rag.embedding.service import namespace_for
from rag.observability.logging import get_logger
from rag.providers.base import (
    EmbeddingProvider,
    Filter,
    ScoredVector,
    SparseVector,
    VectorStore,
)
from rag.providers.sparse import SparseEncoder

_logger = get_logger("retrieval.hybrid")


class HybridRetriever:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        settings: RetrievalSettings,
        *,
        sparse_encoder: SparseEncoder | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._settings = settings
        self._sparse = sparse_encoder

    async def retrieve(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        top_k: int | None = None,
        access_roles: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        query = query.strip()
        if not query:
            return []
        k = top_k or self._settings.top_k
        alpha = self._settings.dense_weight

        dense = await self._embedder.embed_query(query)
        dense_scaled = [v * alpha for v in dense]

        sparse_scaled: SparseVector | None = None
        retrievers = ["dense"]
        if self._sparse is not None:
            sparse = self._sparse.encode_query(query)
            sparse_scaled = SparseVector(
                indices=sparse.indices,
                values=[v * (1.0 - alpha) for v in sparse.values],
            )
            retrievers.append("sparse")

        hits = await self._store.query(
            dense_scaled,
            top_k=k,
            namespace=namespace_for(tenant_id),
            metadata_filter=self._access_filter(tenant_id, access_roles),
            sparse_values=sparse_scaled,
        )
        return [self._to_retrieved(h, retrievers) for h in hits]

    @staticmethod
    def _access_filter(tenant_id: str, access_roles: Sequence[str] | None) -> Filter:
        """Pinecone filter restricting to the tenant and the caller's permissions.

        A chunk is visible if it is public (empty access policy) or its policy intersects
        the caller's roles. ``access_roles=None`` means no role restriction (e.g. admin).
        """
        flt: dict[str, object] = {"tenant_id": tenant_id}
        if access_roles is not None:
            flt["$or"] = [
                {"access_public": True},
                {"access_policy": {"$in": list(access_roles)}},
            ]
        return flt

    @staticmethod
    def _to_retrieved(hit: ScoredVector, retrievers: list[str]) -> RetrievedChunk:
        m = hit.metadata
        meta = DocumentMetadata(
            source=SourceType(str(m.get("source", SourceType.PLAINTEXT))),
            trust_score=float(m.get("trust_score", 0.5)),  # type: ignore[arg-type]
            access_policy=list(m.get("access_policy", [])),  # type: ignore[arg-type]
            tenant_id=str(m.get("tenant_id", "default")),
        )
        chunk = Chunk(
            chunk_id=hit.id,
            document_id=str(m.get("document_id", "")),
            version_id=str(m.get("version_id", "")),
            ordinal=int(m.get("ordinal", 0)),  # type: ignore[arg-type]
            text=str(m.get("text", "")),
            embedding_version=str(m.get("embedding_version") or "") or None,
            metadata=meta,
        )
        return RetrievedChunk(chunk=chunk, score=hit.score, retrievers=list(retrievers))
