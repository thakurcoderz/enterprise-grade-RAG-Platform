"""FastAPI application factory and ASGI entrypoint.

Run locally with::

    uvicorn ragplatform.api.app:app --reload

The app is assembled via :func:`create_app` so tests can build isolated instances.
Provider clients (Postgres, Redis, Pinecone, OpenRouter) are attached to the app
lifespan in later phases; Phase 0 wires only logging, middleware, and health.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ragplatform import __version__
from ragplatform.api.middleware import TraceContextMiddleware
from ragplatform.api.routes import health
from ragplatform.config import Settings, get_settings
from ragplatform.observability.logging import configure_logging, get_logger


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.env != "development")
    logger = get_logger("api.app")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("startup", env=settings.env, version=__version__)
        # Later phases: open DB/Redis/Pinecone/OpenRouter clients here and stash on _app.state.
        yield
        logger.info("shutdown")

    app = FastAPI(
        title="Enterprise RAG Platform",
        version=__version__,
        description="Citation-grounded retrieval-augmented generation at enterprise scale.",
        lifespan=lifespan,
    )
    app.add_middleware(TraceContextMiddleware)
    app.include_router(health.router)
    return app


app = create_app()
