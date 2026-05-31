"""Ingestion endpoint: submit documents to be normalized, chunked, embedded, and indexed."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from rag.api.deps import get_ingestion_pipeline
from rag.domain.models import SourceType
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.sources import InlineSource
from rag.ingestion.sources.base import RawDocument

router = APIRouter(tags=["ingest"])


class InlineDocument(BaseModel):
    text: str = Field(min_length=1)
    source_uri: str
    title: str | None = None
    author: str | None = None
    source: SourceType = SourceType.PLAINTEXT
    trust_score: float = Field(default=0.5, ge=0.0, le=1.0)
    access_policy: list[str] = Field(default_factory=list)
    tenant_id: str = "default"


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
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> IngestResponse:
    raw = [
        RawDocument(
            text=d.text,
            source=d.source,
            source_uri=d.source_uri,
            title=d.title,
            author=d.author,
            trust_score=d.trust_score,
            access_policy=d.access_policy,
            tenant_id=d.tenant_id,
        )
        for d in body.documents
    ]
    result = await pipeline.ingest(InlineSource(raw))
    return IngestResponse(
        created=result.created,
        new_versions=result.new_versions,
        unchanged=result.unchanged,
        batch_duplicates=result.batch_duplicates,
        chunks_written=result.chunks_written,
        errors=result.errors,
    )
