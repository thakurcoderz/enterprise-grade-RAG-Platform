"""Token issuance for development / demo.

Production deployments mint bearer tokens from a real identity provider (OIDC/JWKS) and
keep :attr:`SecuritySettings.allow_dev_token` **false**. For local dev and the bundled UI
there is no IdP, so this endpoint self-issues a signed token for a requested principal —
but only when ``RAG_SECURITY__ALLOW_DEV_TOKEN=true``. When disabled it returns 403 so it
can never be used to forge a privileged principal in production.

The minted token carries the requested ``tenant_id`` and ``roles``; remember that **roles
are matched against each document's ``access_policy`` at retrieval time** — a token can only
read a restricted document if its roles intersect that document's policy (or it is admin).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from rag.api.auth import Principal, sign_token
from rag.config import SecuritySettings

router = APIRouter(prefix="/auth", tags=["auth"])


class DevTokenRequest(BaseModel):
    subject: str = Field(
        default="dev-user",
        description="Identifier recorded as the token subject (the 'who'); free-form.",
        examples=["alice@example.com"],
    )
    tenant_id: str = Field(
        default="default",
        description="Tenant the token is scoped to. All ingest/query is isolated to this "
        "tenant; a token can never read another tenant's data.",
        examples=["demo"],
    )
    roles: list[str] = Field(
        default_factory=list,
        description="Access-group roles carried by the token. At retrieval time these are "
        "matched against each document's access_policy — include a role here to read "
        "documents restricted to that group (e.g. 'eng'). Include the editor role to be "
        "allowed to set access_policy/trust_score at ingest.",
        examples=[["editor", "eng"]],
    )
    is_admin: bool = Field(
        default=False,
        description="Admin principals bypass document-level access filtering entirely "
        "(see every document in their tenant).",
    )


class TokenResponse(BaseModel):
    access_token: str = Field(
        description="Signed bearer token. Send as 'Authorization: Bearer <token>'."
    )
    token_type: str = Field(default="bearer")
    expires_in: int = Field(description="Token lifetime in seconds.")


@router.post(
    "/dev-token",
    response_model=TokenResponse,
    summary="Issue a development bearer token (dev/demo only)",
    response_description="A signed bearer token plus its lifetime.",
)
async def dev_token(body: DevTokenRequest, request: Request) -> TokenResponse:
    """Self-issue a signed token for the requested principal. Disabled (403) unless
    ``RAG_SECURITY__ALLOW_DEV_TOKEN=true``."""
    security: SecuritySettings = request.app.state.settings.security
    if not security.allow_dev_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="dev token issuance is disabled (set RAG_SECURITY__ALLOW_DEV_TOKEN=true "
            "for local dev; use your identity provider in production)",
        )
    if not security.token_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="no token secret configured (set RAG_SECURITY__TOKEN_SECRET)",
        )
    principal = Principal(
        subject=body.subject,
        tenant_id=body.tenant_id,
        roles=body.roles,
        is_admin=body.is_admin,
    )
    token = sign_token(principal, security.token_secret, ttl_seconds=security.token_ttl_seconds)
    return TokenResponse(access_token=token, expires_in=security.token_ttl_seconds)
