"""Tests for the health endpoint and trace-id middleware."""

from __future__ import annotations

import httpx


async def test_health_ok(client: httpx.AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["env"] == "development"
    assert "version" in body


async def test_trace_id_echoed(client: httpx.AsyncClient) -> None:
    resp = await client.get("/health", headers={"X-Trace-Id": "trace-abc"})
    assert resp.headers["X-Trace-Id"] == "trace-abc"


async def test_trace_id_generated(client: httpx.AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.headers.get("X-Trace-Id")
