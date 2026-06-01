"""Health, readiness, and metrics endpoints (ops surface)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from rag import __version__
from rag.observability.metrics import render_latest

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    version: str
    env: str


class ReadyResponse(BaseModel):
    ready: bool
    checks: dict[str, bool]


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Liveness check. Returns 200 whenever the process is up."""
    settings = getattr(request.app.state, "settings", None)
    env = settings.env if settings is not None else "unknown"
    return HealthResponse(status="ok", version=__version__, env=env)


@router.get("/ready", response_model=ReadyResponse)
async def ready(request: Request, response: Response) -> ReadyResponse:
    """Readiness check: are the request-serving dependencies wired?

    Returns 503 until the RAG pipeline is available, so a load balancer / k8s readiness
    probe holds traffic until the app finished building its context at startup.
    """
    state = request.app.state
    checks = {
        "rag_pipeline": getattr(state, "rag_pipeline", None) is not None,
        "ingestion_pipeline": getattr(state, "ingestion_pipeline", None) is not None,
    }
    is_ready = checks["rag_pipeline"]
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(ready=is_ready, checks=checks)


@router.get("/metrics")
async def metrics() -> Response:
    """Prometheus scrape endpoint (text exposition format)."""
    payload, content_type = render_latest()
    return Response(content=payload, media_type=content_type)
