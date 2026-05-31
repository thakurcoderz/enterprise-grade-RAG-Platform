"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from ragplatform import __version__

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    version: str
    env: str


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness check. Returns 200 when the process is up.

    Dependency readiness (Postgres/Redis/Pinecone) is added as a separate ``/ready``
    probe in later phases once those clients are wired into the app lifespan.
    """
    from ragplatform.config import get_settings

    settings = get_settings()
    return HealthResponse(status="ok", version=__version__, env=settings.env)
