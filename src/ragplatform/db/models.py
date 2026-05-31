"""ORM models for documents, versions, and chunks.

Identity & versioning model (PRD §4.1):

* A **document** is identified within a tenant by its ``source_uri`` (natural key).
* Each ingest of changed content creates a new **document_version** (immutable snapshot
  with a ``content_hash``). The document's ``current_version_id`` points at the latest.
* **Chunks** belong to a specific version, so re-chunking/re-embedding never mutates
  history. Provenance metadata lives on the document and is denormalized onto chunks at
  retrieval time.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    ARRAY,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ragplatform.db.base import Base


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("tenant_id", "source_uri", name="uq_documents_tenant_source"),
        Index("ix_documents_tenant", "tenant_id"),
    )

    document_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_uri: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    title: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    author: Mapped[str | None] = mapped_column(String(512), nullable=True)
    trust_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    # Roles/groups permitted to retrieve this document; empty == public within tenant.
    access_policy: Mapped[list[str]] = mapped_column(
        ARRAY(String), nullable=False, default=list
    )
    extra: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False, default=dict)
    current_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    versions: Mapped[list[DocumentVersionRow]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentVersionRow(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "content_hash", name="uq_versions_doc_hash"),
        Index("ix_versions_content_hash", "content_hash"),
    )

    version_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False
    )
    # Monotonic version number within the document (1-based).
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[DocumentRow] = relationship(back_populates="versions")
    chunks: Mapped[list[ChunkRow]] = relationship(
        back_populates="version", cascade="all, delete-orphan"
    )


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("version_id", "ordinal", name="uq_chunks_version_ordinal"),
        Index("ix_chunks_document", "document_id"),
        Index("ix_chunks_version", "version_id"),
    )

    chunk_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[str] = mapped_column(
        ForeignKey("document_versions.version_id", ondelete="CASCADE"), nullable=False
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # Identifies which embedding model/version produced this chunk's vector (set in Phase 2).
    embedding_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    version: Mapped[DocumentVersionRow] = relationship(back_populates="chunks")
