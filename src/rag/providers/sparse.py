"""Sparse (BM25) encoder for the keyword leg of hybrid retrieval.

Wraps ``pinecone-text``'s BM25 encoder. By default it uses the library's pretrained
parameters (fit on MS MARCO) so the system works out-of-the-box without a corpus-fitting
step; production deployments can ``fit`` it on their own corpus for better term statistics.

Document and query encodings are asymmetric in BM25 (term frequency saturation applies to
documents, IDF weighting to queries), so distinct methods are exposed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from rag.providers.base import SparseVector


class SparseEncoder(ABC):
    @abstractmethod
    def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    @abstractmethod
    def encode_query(self, text: str) -> SparseVector: ...


class BM25SparseEncoder(SparseEncoder):
    def __init__(self, encoder: Any | None = None) -> None:
        self._encoder = encoder

    @classmethod
    def default(cls) -> BM25SparseEncoder:
        """Build with pinecone-text's pretrained BM25 parameters."""
        from pinecone_text.sparse import BM25Encoder

        return cls(BM25Encoder.default())

    def fit(self, corpus: Sequence[str]) -> None:
        """Fit term statistics on a corpus (optional; improves over the default)."""
        if self._encoder is None:
            from pinecone_text.sparse import BM25Encoder

            self._encoder = BM25Encoder()
        self._encoder.fit(list(corpus))

    def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        encoded = self._require().encode_documents(list(texts))
        return [self._to_sparse(e) for e in encoded]

    def encode_query(self, text: str) -> SparseVector:
        return self._to_sparse(self._require().encode_queries(text))

    def _require(self) -> Any:
        if self._encoder is None:  # pragma: no cover - misconfiguration guard
            raise RuntimeError("BM25 encoder not initialized; use .default() or .fit()")
        return self._encoder

    @staticmethod
    def _to_sparse(encoded: dict[str, Any]) -> SparseVector:
        return SparseVector(
            indices=list(encoded["indices"]),
            values=[float(v) for v in encoded["values"]],
        )
