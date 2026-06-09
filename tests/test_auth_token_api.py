"""Tests for the dev-token endpoint and CORS wiring."""

from __future__ import annotations

import httpx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from rag.api.app import create_app
from rag.api.auth import verify_token
from rag.config import CorsSettings, SecuritySettings, Settings
from tests.conftest import TEST_TOKEN_SECRET


def _app(*, allow_dev_token: bool = False, cors_origins: list[str] | None = None) -> FastAPI:
    return create_app(
        Settings(
            env="development",
            log_level="WARNING",
            security=SecuritySettings(
                auth_required=True,
                token_secret=TEST_TOKEN_SECRET,
                allow_dev_token=allow_dev_token,
            ),
            cors=CorsSettings(allow_origins=cors_origins or []),
        ),
        build_context=False,
    )


async def _client(app: FastAPI) -> tuple[LifespanManager, httpx.AsyncClient]:
    manager = LifespanManager(app)
    await manager.__aenter__()
    transport = httpx.ASGITransport(app=app)
    return manager, httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_dev_token_disabled_by_default() -> None:
    manager, client = await _client(_app(allow_dev_token=False))
    try:
        resp = await client.post("/auth/dev-token", json={"tenant_id": "demo", "roles": ["editor"]})
        assert resp.status_code == 403
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_dev_token_enabled_mints_usable_token() -> None:
    manager, client = await _client(_app(allow_dev_token=True))
    try:
        resp = await client.post(
            "/auth/dev-token",
            json={"subject": "alice", "tenant_id": "demo", "roles": ["editor", "eng"]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["token_type"] == "bearer"
        assert body["expires_in"] > 0
        principal = verify_token(body["access_token"], TEST_TOKEN_SECRET)
        assert principal.tenant_id == "demo"
        assert principal.roles == ["editor", "eng"]
        assert principal.is_admin is False
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_cors_preflight_reflects_configured_origin() -> None:
    origin = "http://localhost:3000"
    manager, client = await _client(_app(cors_origins=[origin]))
    try:
        resp = await client.options(
            "/query",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)


async def test_no_cors_headers_when_unconfigured() -> None:
    manager, client = await _client(_app())  # empty allow_origins → middleware not added
    try:
        resp = await client.options(
            "/query",
            headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert resp.headers.get("access-control-allow-origin") is None
    finally:
        await client.aclose()
        await manager.__aexit__(None, None, None)
