"""Ingestion endpoint: submit documents to be normalized, chunked, embedded, and indexed.

Documents are bound to the authenticated principal's ``tenant_id`` (the body cannot set it),
preventing cross-tenant corpus poisoning. Setting ``access_policy`` or a non-default
``trust_score`` requires the editor role, so ordinary callers cannot self-publish
public/high-trust documents. See :mod:`rag.api.auth`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from rag.api.auth import Principal, get_current_principal, is_editor
from rag.api.deps import get_ingestion_pipeline
from rag.domain.models import SourceType
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.sources import InlineSource
from rag.ingestion.sources.base import RawDocument
from rag.observability.metrics import rag_ingest_documents_total

router = APIRouter(tags=["ingest"])

_DEFAULT_TRUST = 0.5


class InlineDocument(BaseModel):
    text: str = Field(min_length=1)
    source_uri: str
    title: str | None = None
    author: str | None = None
    source: SourceType = SourceType.PLAINTEXT
    trust_score: float = Field(default=_DEFAULT_TRUST, ge=0.0, le=1.0)
    access_policy: list[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    documents: list[InlineDocument] = Field(min_length=1)


class IngestResponse(BaseModel):
    created: int
    new_versions: int
    unchanged: int
    batch_duplicates: int
    chunks_written: int
    errors: list[str]


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    body: IngestRequest,
    request: Request,
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    principal: Principal = Depends(get_current_principal),
) -> IngestResponse:
    security = request.app.state.settings.security
    if not is_editor(principal, security):
        # Non-editors may only ingest private, default-trust documents into their tenant.
        offending = [
            d for d in body.documents if d.access_policy or d.trust_score != _DEFAULT_TRUST
        ]
        if offending:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="setting access_policy or trust_score requires the editor role",
            )

    raw = [
        RawDocument(
            text=d.text,
            source=d.source,
            source_uri=d.source_uri,
            title=d.title,
            author=d.author,
            trust_score=d.trust_score,
            access_policy=d.access_policy,
            tenant_id=principal.tenant_id,
        )
        for d in body.documents
    ]
    result = await pipeline.ingest(InlineSource(raw))
    rag_ingest_documents_total.labels(status="created").inc(result.created)
    rag_ingest_documents_total.labels(status="new_version").inc(result.new_versions)
    rag_ingest_documents_total.labels(status="unchanged").inc(result.unchanged)
    rag_ingest_documents_total.labels(status="batch_duplicate").inc(result.batch_duplicates)
    rag_ingest_documents_total.labels(status="error").inc(len(result.errors))
    return IngestResponse(
        created=result.created,
        new_versions=result.new_versions,
        unchanged=result.unchanged,
        batch_duplicates=result.batch_duplicates,
        chunks_written=result.chunks_written,
        errors=result.errors,
    )
