"""Core domain models.

These are transport-/storage-agnostic representations used throughout the pipeline:
ingestion produces :class:`Document` and :class:`Chunk`; retrieval produces
:class:`RetrievedChunk`; the confidence engine produces :class:`ConfidenceScore`; and
generation produces an :class:`Answer` with :class:`Citation` references.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return uuid4().hex


class SourceType(StrEnum):
    """Origin of an ingested document."""

    PDF = "pdf"
    WIKI = "wiki"
    DATABASE = "database"
    API = "api"
    CLOUD_STORAGE = "cloud_storage"
    WEB = "web"
    PLAINTEXT = "plaintext"


class DocumentMetadata(BaseModel):
    """Provenance and access metadata attached to every document and chunk.

    Mirrors the PRD §4.1 metadata requirements. ``access_policy`` holds the set of
    role/group identifiers permitted to retrieve the document; retrieval filters on it.
    """

    source: SourceType
    source_uri: str | None = None
    author: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
    # 0..1 trust weighting used by the confidence engine (verified internal docs ~1.0).
    trust_score: float = Field(default=0.5, ge=0.0, le=1.0)
    # Roles/groups allowed to access this document. Empty == public within the tenant.
    access_policy: list[str] = Field(default_factory=list)
    tenant_id: str = "default"
    extra: dict[str, str] = Field(default_factory=dict)


class Document(BaseModel):
    """A normalized source document prior to chunking."""

    document_id: str = Field(default_factory=_new_id)
    version_id: str = Field(default_factory=_new_id)
    title: str | None = None
    text: str
    # Stable hash of normalized content, used for deduplication and version detection.
    content_hash: str
    metadata: DocumentMetadata


class Chunk(BaseModel):
    """A retrievable slice of a document."""

    chunk_id: str = Field(default_factory=_new_id)
    document_id: str
    version_id: str
    # Ordinal position of this chunk within its document (0-based).
    ordinal: int
    text: str
    # Set once embedded; identifies the embedding model/version for cache + reindex.
    embedding_version: str | None = None
    metadata: DocumentMetadata


class RetrievedChunk(BaseModel):
    """A chunk returned by the retrieval layer, carrying scoring provenance."""

    chunk: Chunk
    # Final score used for ordering (post-merge, or post-rerank if reranked).
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None
    # Which retrievers surfaced this chunk; used for retriever-agreement confidence.
    retrievers: list[str] = Field(default_factory=list)


class ConfidenceScore(BaseModel):
    """Trustworthiness of the retrieved evidence for a query (PRD §4.6)."""

    value: float = Field(ge=0.0, le=1.0)
    freshness: float = Field(ge=0.0, le=1.0)
    source_quality: float = Field(ge=0.0, le=1.0)
    retriever_agreement: float = Field(ge=0.0, le=1.0)
    semantic_alignment: float = Field(ge=0.0, le=1.0)

    @property
    def is_confident(self) -> bool:  # threshold applied by caller; convenience only
        return self.value > 0.0


class Citation(BaseModel):
    """A reference backing a factual claim in the answer."""

    chunk_id: str
    document_id: str
    source_uri: str | None = None
    # Human-facing label rendered inline, e.g. "Doc-18, Chunk-44".
    label: str
    quote: str | None = None


class Answer(BaseModel):
    """The final, citation-backed response delivered to the caller."""

    query: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: ConfidenceScore | None = None
    # True when the fallback policy fired (insufficient evidence, etc.).
    is_fallback: bool = False
    # Optional guidance returned with a fallback (e.g. narrow/rephrase the query).
    suggestions: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
