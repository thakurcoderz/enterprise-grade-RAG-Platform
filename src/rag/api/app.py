"""FastAPI application factory and ASGI entrypoint.

Run locally with::

    uvicorn rag.api.app:app --reload

The app is assembled via :func:`create_app` so tests can build isolated instances. When
``build_context`` is true (the default), the lifespan constructs an
:class:`~rag.bootstrap.AppContext` from settings/.env — opening OpenRouter, Pinecone, and
Postgres — and stashes the ingestion + RAG pipelines on ``app.state``. Tests pass
``build_context=False`` and inject fakes onto ``app.state`` to avoid any network.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag import __version__
from rag.api.middleware import TraceContextMiddleware
from rag.api.routes import admin, auth, conversations, health, ingest, query
from rag.config import Settings, get_settings
from rag.observability.logging import configure_logging, get_logger


def create_app(settings: Settings | None = None, *, build_context: bool = True) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.env != "development")
    logger = get_logger("api.app")

    @asynccontextmanager
    async def lifespan(app_: FastAPI) -> AsyncIterator[None]:
        logger.info("startup", env=settings.env, version=__version__)
        context = None
        if build_context:
            from rag.bootstrap import AppContext

            context = await AppContext.create(settings)
            app_.state.context = context
            app_.state.rag_pipeline = context.rag_pipeline
            app_.state.ingestion_pipeline = context.ingestion_pipeline
            app_.state.session_factory = context.session_factory
            app_.state.condenser = context.condenser
            app_.state.turn_router = context.turn_router
        yield
        if context is not None:
            await context.aclose()
        logger.info("shutdown")

    app = FastAPI(
        title="Enterprise RAG Platform",
        version=__version__,
        description="Citation-grounded retrieval-augmented generation at enterprise scale.",
        lifespan=lifespan,
    )
    # Stored so auth/RBAC dependencies read this app's settings (not the global singleton),
    # keeping tests hermetic.
    app.state.settings = settings
    app.add_middleware(TraceContextMiddleware)
    if settings.cors.allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors.allow_origins,
            allow_credentials=settings.cors.allow_credentials,
            allow_methods=settings.cors.allow_methods,
            allow_headers=settings.cors.allow_headers,
        )
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(ingest.router)
    app.include_router(query.router)
    app.include_router(conversations.router)
    app.include_router(admin.router)
    return app


app = create_app()
