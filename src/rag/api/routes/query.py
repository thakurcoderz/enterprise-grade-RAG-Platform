"""Query endpoint: grounded, citation-backed answers.

.. warning::
   **UNAUTHENTICATED — do not expose externally yet.** ``tenant_id`` and ``access_roles``
   are currently taken from the request body and trusted as-is, so a caller can read any
   tenant's data or escalate privileges (``access_roles=None`` ⇒ admin/no filtering).
   Phase 7 (Security Hardening) replaces this with an auth dependency
   (``Depends(get_current_principal)``): ``tenant_id`` and ``access_roles`` will be sourced
   from a verified token/principal, the body fields dropped, and admin behavior gated on a
   server-side ``principal.is_admin`` check. Tracked against the Phase 7 milestone.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from rag.api.deps import get_rag_pipeline
from rag.domain.models import Citation, ConfidenceScore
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
    confidence: ConfidenceScore | None = None
    suggestions: list[str] = []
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
        confidence=answer.confidence,
        suggestions=answer.suggestions,
        trace_id=answer.trace_id,
    )
