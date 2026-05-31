"""Provider abstractions and implementations.

All external backends sit behind the ABCs in :mod:`rag.providers.base` so they
can be swapped or faked in tests. Concrete clients (OpenRouter, Pinecone) and in-memory
fakes implement those interfaces.
"""

from rag.providers.base import (
    EmbeddingProvider,
    LLMProvider,
    ScoredVector,
    SparseVector,
    VectorRecord,
    VectorStore,
)

__all__ = [
    "EmbeddingProvider",
    "LLMProvider",
    "ScoredVector",
    "SparseVector",
    "VectorRecord",
    "VectorStore",
]
