"""Query endpoint: grounded, citation-backed answers.

Tenant and access scope are taken from the **verified principal**, not the request body, so
a caller can only ever read its own tenant's data and only documents its roles permit
(admins bypass document-level filtering). See :mod:`rag.api.auth`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_rag_pipeline
from rag.domain.models import Citation, ConfidenceScore
from rag.observability.metrics import record_query
from rag.retrieval.pipeline import RagPipeline

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    query: str = Field(
        min_length=1,
        description="Natural-language question. Answered ONLY from documents in your "
        "tenant that your token's roles are permitted to read; tenant/roles come from the "
        "bearer token, not this body.",
        examples=["How do I rotate AWS access keys?"],
    )


class QueryResponse(BaseModel):
    query: str = Field(description="Echo of the submitted query.")
    answer: str = Field(
        description="Grounded answer, or the insufficient-evidence message when is_fallback."
    )
    citations: list[Citation] = Field(
        description="Sources supporting the answer; empty on a fallback."
    )
    is_fallback: bool = Field(
        description="True when the system declined to answer (no/weak evidence) rather than "
        "risk a hallucination. NOTE: an empty result can mean either nothing is indexed OR "
        "matching documents exist but your roles can't read them (see /admin "
        "retrieval-diagnostics)."
    )
    confidence: ConfidenceScore | None = Field(
        default=None, description="Confidence breakdown; null when nothing was retrieved."
    )
    suggestions: list[str] = Field(
        default=[], description="Actionable next steps when the query falls back."
    )
    trace_id: str | None = Field(default=None, description="Request trace id for log correlation.")


@router.post("/query", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    request: Request,
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(get_current_principal),
) -> QueryResponse:
    trace_id = getattr(request.state, "trace_id", None)
    answer = await pipeline.answer(
        body.query,
        tenant_id=principal.tenant_id,
        access_roles=principal.access_roles,
        trace_id=trace_id,
    )
    record_query(
        is_fallback=answer.is_fallback,
        confidence=answer.confidence.value if answer.confidence else None,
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
