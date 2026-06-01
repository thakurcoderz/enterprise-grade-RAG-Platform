"""Unit tests for token signing/verification and RBAC helpers."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from rag.api.auth import Principal, is_editor, sign_token, verify_token
from rag.config import SecuritySettings

_SECRET = "unit-test-secret"


def test_sign_and_verify_round_trip() -> None:
    p = Principal(subject="u1", tenant_id="acme", roles=["editor"], is_admin=False)
    token = sign_token(p, _SECRET, ttl_seconds=60)
    got = verify_token(token, _SECRET)
    assert got.tenant_id == "acme"
    assert got.roles == ["editor"]
    assert got.is_admin is False


def test_admin_access_roles_is_unrestricted() -> None:
    assert Principal(subject="a", tenant_id="t", is_admin=True).access_roles is None
    assert Principal(subject="u", tenant_id="t", roles=["sre"]).access_roles == ["sre"]


def test_tampered_signature_is_rejected() -> None:
    p = Principal(subject="u1", tenant_id="acme")
    token = sign_token(p, _SECRET, ttl_seconds=60)
    body, _, _sig = token.partition(".")
    forged = f"{body}.{'A' * 43}"
    with pytest.raises(HTTPException) as exc:
        verify_token(forged, _SECRET)
    assert exc.value.status_code == 401


def test_wrong_secret_is_rejected() -> None:
    token = sign_token(Principal(subject="u", tenant_id="t"), _SECRET, ttl_seconds=60)
    with pytest.raises(HTTPException):
        verify_token(token, "different-secret")


def test_expired_token_is_rejected() -> None:
    token = sign_token(Principal(subject="u", tenant_id="t"), _SECRET, ttl_seconds=60, now=0)
    with pytest.raises(HTTPException) as exc:
        verify_token(token, _SECRET, now=10_000)
    assert exc.value.status_code == 401


def test_is_editor() -> None:
    sec = SecuritySettings(editor_role="editor")
    assert is_editor(Principal(subject="a", tenant_id="t", is_admin=True), sec)
    assert is_editor(Principal(subject="e", tenant_id="t", roles=["editor"]), sec)
    assert not is_editor(Principal(subject="v", tenant_id="t", roles=["viewer"]), sec)
