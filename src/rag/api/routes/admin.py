"""Admin-only operational endpoints.

These surface information that must never reach normal callers — e.g. the existence of
documents a non-admin role cannot see. Every route here requires an admin principal.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_rag_pipeline
from rag.retrieval.pipeline import RagPipeline

router = APIRouter(prefix="/admin", tags=["admin"])


def require_admin(principal: Principal = Depends(get_current_principal)) -> Principal:
    """Dependency that admits only admin principals (403 otherwise)."""
    if not principal.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="admin privileges required"
        )
    return principal


class DiagnoseRequest(BaseModel):
    query: str = Field(min_length=1, description="The query to diagnose retrieval for.")
    simulate_roles: list[str] | None = Field(
        default=None,
        description="Roles to simulate as the caller. null = no access filter (what an "
        "admin sees). Pass e.g. ['editor'] to reproduce what that role would retrieve.",
        examples=[["editor"]],
    )


class DiagnoseResponse(BaseModel):
    query: str
    tenant_id: str
    simulated_roles: list[str] | None
    total_in_tenant: int = Field(
        description="Chunks matching the tenant with NO access filter (capped at top_k)."
    )
    visible: int = Field(description="Chunks the simulated roles are actually allowed to see.")
    blocked: int = Field(description="total_in_tenant - visible (hidden by access_policy).")
    blocking_policies: list[str] = Field(
        description="The distinct access_policy values present on the blocked chunks — "
        "add one of these roles to a token to unblock those documents."
    )
    blocked_sources: list[str] = Field(
        description="Source URIs of the blocked documents (admin-only visibility)."
    )


@router.post(
    "/retrieval-diagnostics",
    response_model=DiagnoseResponse,
    summary="Explain why a query retrieves (or hides) documents (admin only)",
    response_description="Counts of total vs. visible vs. access-blocked chunks.",
)
async def retrieval_diagnostics(
    body: DiagnoseRequest,
    request: Request,
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(require_admin),
) -> DiagnoseResponse:
    """Diagnose retrieval for the admin's own tenant: distinguishes "nothing indexed" from
    "indexed but hidden by access_policy", and names the policies doing the blocking."""
    diag = await pipeline.diagnose_retrieval(
        body.query, tenant_id=principal.tenant_id, simulate_roles=body.simulate_roles
    )
    return DiagnoseResponse(
        query=diag.query,
        tenant_id=diag.tenant_id,
        simulated_roles=diag.simulated_roles,
        total_in_tenant=diag.total_in_tenant,
        visible=diag.visible,
        blocked=diag.blocked,
        blocking_policies=diag.blocking_policies,
        blocked_sources=diag.blocked_sources,
    )
