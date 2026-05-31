"""Query endpoint: grounded, citation-backed answers."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from rag.api.deps import get_rag_pipeline
from rag.domain.models import Citation
from rag.retrieval.pipeline import RagPipeline

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    tenant_id: str = "default"
    # Caller's roles for document-level access filtering; null = no role restriction.
    access_roles: list[str] | None = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    is_fallback: bool
    trace_id: str | None = None


@router.post("/query", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    request: Request,
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> QueryResponse:
    trace_id = getattr(request.state, "trace_id", None)
    answer = await pipeline.answer(
        body.query,
        tenant_id=body.tenant_id,
        access_roles=body.access_roles,
        trace_id=trace_id,
    )
    return QueryResponse(
        query=answer.query,
        answer=answer.text,
        citations=answer.citations,
        is_fallback=answer.is_fallback,
        trace_id=answer.trace_id,
    )
