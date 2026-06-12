"""FastAPI dependencies exposing the wired pipelines from app state.

The app lifespan builds an :class:`~rag.bootstrap.AppContext` and stores the pipelines on
``app.state``. These dependencies surface them to routes and are trivially overridable in
tests via ``app.dependency_overrides`` (so handlers can run against fakes, no network).
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from rag.chat.intent import TurnRouter
from rag.generation.condense import QuestionCondenser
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


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory = getattr(request.app.state, "session_factory", None)
    if factory is None:  # pragma: no cover - startup failure
        raise HTTPException(status_code=503, detail="database unavailable")
    async with factory() as session:
        yield session


def get_condenser(request: Request) -> QuestionCondenser:
    condenser = getattr(request.app.state, "condenser", None)
    if not isinstance(condenser, QuestionCondenser):  # pragma: no cover
        raise HTTPException(status_code=503, detail="condenser unavailable")
    return condenser


def get_turn_router(request: Request) -> TurnRouter:
    router = getattr(request.app.state, "turn_router", None)
    if not isinstance(router, TurnRouter):  # pragma: no cover - startup failure
        raise HTTPException(status_code=503, detail="turn router unavailable")
    return router
