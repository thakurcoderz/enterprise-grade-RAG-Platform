"""Bearer-token authentication + RBAC (PRD §4.10).

Tokens are HMAC-SHA256 signed (stdlib only — no external IdP required to demonstrate the
model) and carry the caller's ``tenant_id`` and ``roles``. The critical invariant: retrieval
and ingestion derive tenant + access scope from the **verified principal**, never from the
request body. A caller therefore cannot read another tenant's data, self-escalate roles, or
publish public/high-trust documents without the editor role.

The signing scheme is JWT-like (``base64url(payload).base64url(sig)``) but intentionally
minimal; swap :func:`sign_token`/:func:`verify_token` for a real JWT/JWKS verifier when an
IdP is introduced — the dependency surface stays the same.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from rag.config import SecuritySettings, get_settings

# Declared so OpenAPI advertises bearer auth — this is what makes Swagger's "Authorize"
# button appear. ``auto_error=False`` lets us keep our own 401 messages and the
# ``auth_required=False`` dev bypass below.
_bearer_scheme = HTTPBearer(
    auto_error=False,
    description="HMAC-signed bearer token from the token issuer (see sign_token).",
)


class Principal(BaseModel):
    """An authenticated caller."""

    subject: str
    tenant_id: str
    roles: list[str] = Field(default_factory=list)
    is_admin: bool = False

    @property
    def access_roles(self) -> list[str] | None:
        """Roles used for document-level access filtering; ``None`` (admin) = unrestricted."""
        return None if self.is_admin else self.roles


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _sign(body: str, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    return _b64e(digest)


def sign_token(
    principal: Principal, secret: str, *, ttl_seconds: int, now: float | None = None
) -> str:
    """Mint a signed bearer token for a principal (used by the IdP / token issuer / tests)."""
    issued = int(now if now is not None else time.time())
    payload: dict[str, Any] = {
        "sub": principal.subject,
        "tenant_id": principal.tenant_id,
        "roles": principal.roles,
        "is_admin": principal.is_admin,
        "iat": issued,
        "exp": issued + ttl_seconds,
    }
    body = _b64e(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    return f"{body}.{_sign(body, secret)}"


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def verify_token(token: str, secret: str, *, now: float | None = None) -> Principal:
    """Verify a token's signature + expiry and return its principal, or raise 401."""
    try:
        body, signature = token.split(".", 1)
    except ValueError:
        raise _unauthorized("malformed token") from None
    if not hmac.compare_digest(signature, _sign(body, secret)):
        raise _unauthorized("invalid token signature")
    try:
        payload = json.loads(_b64d(body))
    except (ValueError, json.JSONDecodeError):
        raise _unauthorized("malformed token payload") from None
    clock = now if now is not None else time.time()
    if int(payload.get("exp", 0)) < int(clock):
        raise _unauthorized("token expired")
    return Principal(
        subject=str(payload.get("sub", "")),
        tenant_id=str(payload["tenant_id"]),
        roles=list(payload.get("roles", [])),
        is_admin=bool(payload.get("is_admin", False)),
    )


def _security_settings(request: Request) -> SecuritySettings:
    settings = getattr(request.app.state, "settings", None)
    return settings.security if settings is not None else get_settings().security


def get_current_principal(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> Principal:
    """FastAPI dependency: resolve the verified principal from the bearer token.

    When ``auth_required`` is disabled (local dev only) requests run as a dev admin so the
    app is usable without minting tokens; production keeps it enabled.
    """
    security = _security_settings(request)
    if not security.auth_required:
        return Principal(subject="dev", tenant_id="default", is_admin=True)
    if not security.token_secret:  # pragma: no cover - misconfiguration guard
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="auth is required but no token secret is configured",
        )
    if credentials is None or not credentials.credentials:
        raise _unauthorized("missing or malformed Authorization header")
    return verify_token(credentials.credentials, security.token_secret)


def is_editor(principal: Principal, security: SecuritySettings) -> bool:
    """Whether the principal may set document access_policy / trust_score at ingest."""
    return principal.is_admin or security.editor_role in principal.roles
