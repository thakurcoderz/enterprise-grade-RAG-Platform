"""Provider interfaces shared across the platform.

Keeping these abstract lets retrieval/generation depend on capabilities rather than
concrete SDKs: OpenRouter, Pinecone, and in-memory fakes all implement them. Sparse
vectors are defined here (used by the hybrid retrieval leg in Phase 3) but dense-only
flows simply leave them unset.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# Metadata values Pinecone accepts (str, number, bool, list[str]).
MetadataValue = str | int | float | bool | list[str]
Metadata = Mapping[str, MetadataValue]
# A vector-store metadata filter: equality plus operators ($in/$eq/$ne/$or/...), so values
# may themselves be dicts or lists. Kept loose intentionally.
Filter = Mapping[str, Any]


@dataclass(slots=True)
class SparseVector:
    """A sparse embedding as parallel index/value arrays (BM25/SPLADE, Phase 3)."""

    indices: list[int]
    values: list[float]


@dataclass(slots=True)
class VectorRecord:
    """A record to upsert into the vector store."""

    id: str
    values: list[float]
    metadata: dict[str, MetadataValue] = field(default_factory=dict)
    sparse_values: SparseVector | None = None


@dataclass(slots=True)
class ScoredVector:
    """A search hit from the vector store."""

    id: str
    score: float
    metadata: dict[str, MetadataValue] = field(default_factory=dict)


class EmbeddingProvider(ABC):
    """Produces dense embeddings for documents and queries."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Output dimensionality (must match the vector index)."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Stable identifier for the model+config, stamped onto chunks for reindexing."""

    @abstractmethod
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents."""

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query (defaults to a one-element batch)."""
        return (await self.embed([text]))[0]


class LLMProvider(ABC):
    """Chat-completion generation (used by the constrained generator in Phase 3)."""

    @abstractmethod
    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Return the assistant message text for the given system+user prompt."""

    # Declared as a plain def (not async def): implementations are async generators
    # (async def ... yield), which satisfy the AsyncIterator[str] return type while
    # keeping the method abstract.
    @abstractmethod
    def complete_stream(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield assistant message text deltas as they are generated."""


class VectorStore(ABC):
    """ANN vector index supporting dense (and, in Phase 3, sparse-dense) search."""

    @abstractmethod
    async def ensure_index(self) -> None:
        """Create the index if it does not exist (idempotent)."""

    @abstractmethod
    async def upsert(self, records: Sequence[VectorRecord], *, namespace: str = "") -> int:
        """Upsert records into a namespace; returns the count upserted."""

    @abstractmethod
    async def query(
        self,
        values: list[float],
        *,
        top_k: int,
        namespace: str = "",
        metadata_filter: Filter | None = None,
        sparse_values: SparseVector | None = None,
    ) -> list[ScoredVector]:
        """Return the top_k nearest records, optionally filtered/hybridized."""

    @abstractmethod
    async def delete(self, ids: Sequence[str], *, namespace: str = "") -> None:
        """Delete records by id from a namespace."""
