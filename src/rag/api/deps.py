"""FastAPI dependencies exposing the wired pipelines from app state.

The app lifespan builds an :class:`~rag.bootstrap.AppContext` and stores the pipelines on
``app.state``. These dependencies surface them to routes and are trivially overridable in
tests via ``app.dependency_overrides`` (so handlers can run against fakes, no network).
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from rag.ingestion.pipeline import IngestionPipeline
from rag.retrieval.pipeline import RagPipeline


def get_rag_pipeline(request: Request) -> RagPipeline:
    pipeline = getattr(request.app.state, "rag_pipeline", None)
    if not isinstance(pipeline, RagPipeline):  # pragma: no cover - startup failure
        raise HTTPException(status_code=503, detail="RAG pipeline unavailable")
    return pipeline


def get_ingestion_pipeline(request: Request) -> IngestionPipeline:
    pipeline = getattr(request.app.state, "ingestion_pipeline", None)
    if not isinstance(pipeline, IngestionPipeline):  # pragma: no cover
        raise HTTPException(status_code=503, detail="Ingestion pipeline unavailable")
    return pipeline
