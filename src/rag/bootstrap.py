"""Composition root — builds providers and services from settings (.env).

This is the single place that reads configuration (loaded from environment / ``.env`` via
:func:`rag.config.get_settings`) and wires concrete backends together. The FastAPI app
lifespan (Phase 3) constructs an :class:`AppContext` here and stashes it on app state; the
ingestion pipeline and query pipeline depend only on the resulting interfaces, so swapping
in fakes for tests is a one-line change.

Secrets (OpenRouter / Pinecone API keys) are never hardcoded — they come from ``.env``.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunking.semantic import SemanticChunker
from rag.config import Settings, get_settings
from rag.db.base import create_engine, create_session_factory
from rag.embedding.service import IndexingService
from rag.ingestion.pipeline import IngestionPipeline
from rag.observability.logging import get_logger
from rag.providers.base import EmbeddingProvider, VectorStore
from rag.providers.openrouter import OpenRouterClient
from rag.providers.pinecone_store import PineconeVectorStore

_logger = get_logger("bootstrap")


def build_embedding_provider(settings: Settings) -> OpenRouterClient:
    """OpenRouter client (embeddings + chat) configured from settings/.env."""
    return OpenRouterClient(settings.openrouter)


def build_vector_store(settings: Settings, *, dimension: int) -> PineconeVectorStore:
    """Pinecone vector store sized to the embedding dimensionality."""
    return PineconeVectorStore(settings.pinecone, dimension=dimension)


def build_chunker(settings: Settings) -> SemanticChunker:
    return SemanticChunker()


def build_indexing_service(
    settings: Settings,
    *,
    embedder: EmbeddingProvider,
    vector_store: VectorStore,
) -> IndexingService:
    return IndexingService(build_chunker(settings), embedder, vector_store)


@dataclass(slots=True)
class AppContext:
    """Live application dependencies, opened at startup and closed at shutdown."""

    settings: Settings
    embedder: OpenRouterClient
    vector_store: PineconeVectorStore
    indexing_service: IndexingService
    ingestion_pipeline: IngestionPipeline
    _engine: object  # AsyncEngine; typed loosely to avoid import here

    @classmethod
    async def create(cls, settings: Settings | None = None) -> AppContext:
        settings = settings or get_settings()
        embedder = build_embedding_provider(settings)
        vector_store = build_vector_store(settings, dimension=settings.openrouter.embedding_dim)
        indexing = build_indexing_service(
            settings, embedder=embedder, vector_store=vector_store
        )

        engine = create_engine(settings.postgres.dsn)
        session_factory = create_session_factory(engine)
        pipeline = IngestionPipeline(session_factory, chunker=indexing.index_document)

        await vector_store.ensure_index()
        _logger.info("app_context_ready", embedding_model=settings.openrouter.embedding_model)
        return cls(
            settings=settings,
            embedder=embedder,
            vector_store=vector_store,
            indexing_service=indexing,
            ingestion_pipeline=pipeline,
            _engine=engine,
        )

    async def aclose(self) -> None:
        await self.embedder.aclose()
        await self.vector_store.aclose()
        from sqlalchemy.ext.asyncio import AsyncEngine

        if isinstance(self._engine, AsyncEngine):
            await self._engine.dispose()
