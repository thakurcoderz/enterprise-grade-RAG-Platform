"""Tests for the ops surface: /metrics, /ready, and request metric recording."""

from __future__ import annotations

import httpx
from fastapi import FastAPI

from tests.conftest import auth_headers
from tests.test_api_routes import _seed_pipeline


async def test_metrics_endpoint_exposes_prometheus_text(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert "rag_http_requests_total" in resp.text


async def test_request_metrics_are_recorded(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.rag_pipeline = await _seed_pipeline()
    await client.post(
        "/query", json={"query": "why did the deployment fail?"}, headers=auth_headers()
    )
    metrics = (await client.get("/metrics")).text
    # The query was answered (not a fallback) → the answered counter advanced.
    assert 'rag_queries_total{outcome="answered"}' in metrics
    assert "rag_http_request_duration_seconds" in metrics


async def test_ready_returns_503_until_pipeline_wired(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    not_ready = await client.get("/ready")
    assert not_ready.status_code == 503
    assert not_ready.json()["ready"] is False

    app.state.rag_pipeline = await _seed_pipeline()
    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True


async def test_health_is_always_ok(app: FastAPI, client: httpx.AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
