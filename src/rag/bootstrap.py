"""Composition root — builds providers and services from settings (.env).

The single place that reads configuration (from environment / ``.env`` via
:func:`rag.config.get_settings`) and wires concrete backends together. The FastAPI app
lifespan constructs an :class:`AppContext` here and stashes it on app state; ingestion and
query handlers depend only on the resulting objects, so tests substitute fakes freely.

Secrets (OpenRouter / Pinecone API keys) are never hardcoded — they come from ``.env``.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.chat.intent import TurnRouter
from rag.chunking.semantic import SemanticChunker
from rag.config import Settings, get_settings
from rag.db.base import create_engine, create_session_factory
from rag.embedding.service import IndexingService
from rag.generation.condense import QuestionCondenser
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.pipeline import IngestionPipeline
from rag.observability.logging import get_logger
from rag.providers.cache import Cache, CachingEmbeddingProvider, RedisCache
from rag.providers.openrouter import OpenRouterClient
from rag.providers.pinecone_store import PineconeVectorStore
from rag.providers.reranker import CrossEncoderReranker, IdentityReranker, Reranker
from rag.providers.sparse import BM25SparseEncoder, SparseEncoder
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline

_logger = get_logger("bootstrap")


def build_sparse_encoder(settings: Settings) -> SparseEncoder | None:
    if not settings.retrieval.enable_sparse:
        return None
    return BM25SparseEncoder.default()


def build_reranker(settings: Settings) -> Reranker:
    model = settings.retrieval.reranker_model
    return CrossEncoderReranker(model) if model else IdentityReranker()


def build_cache(settings: Settings) -> Cache | None:
    return RedisCache(settings.redis) if settings.redis.enabled else None


@dataclass(slots=True)
class AppContext:
    """Live application dependencies, opened at startup and closed at shutdown."""

    settings: Settings
    embedder: OpenRouterClient
    vector_store: PineconeVectorStore
    indexing_service: IndexingService
    ingestion_pipeline: IngestionPipeline
    rag_pipeline: RagPipeline
    cache: Cache | None
    condenser: QuestionCondenser
    turn_router: TurnRouter
    session_factory: object  # async_sessionmaker[AsyncSession]
    _engine: object  # AsyncEngine; typed loosely to avoid import here

    @classmethod
    async def create(cls, settings: Settings | None = None) -> AppContext:
        settings = settings or get_settings()
        embedder = OpenRouterClient(settings.openrouter)
        condenser = QuestionCondenser(embedder)
        turn_router = TurnRouter(embedder)
        cache = build_cache(settings)
        # Memoize embeddings behind the cache; generation still uses the raw client.
        embed_provider = (
            CachingEmbeddingProvider(
                embedder, cache, ttl_seconds=settings.redis.embedding_ttl_seconds
            )
            if cache is not None
            else embedder
        )

        vector_store = PineconeVectorStore(
            settings.pinecone, dimension=settings.openrouter.embedding_dim
        )
        sparse = build_sparse_encoder(settings)
        indexing = IndexingService(
            SemanticChunker(), embed_provider, vector_store, sparse_encoder=sparse
        )

        engine = create_engine(settings.postgres.dsn)
        session_factory = create_session_factory(engine)
        ingestion = IngestionPipeline(
            session_factory, chunker=indexing.index_document, cache=cache
        )

        retriever = HybridRetriever(
            embed_provider, vector_store, settings.retrieval, sparse_encoder=sparse
        )
        generator = ConstrainedGenerator(embedder)
        rag_pipeline = RagPipeline(
            retriever,
            build_reranker(settings),
            generator,
            settings.retrieval,
            cache=cache,
            response_ttl_seconds=settings.redis.response_ttl_seconds,
        )

        await vector_store.ensure_index()
        _logger.info(
            "app_context_ready",
            embedding_model=settings.openrouter.embedding_model,
            cache_enabled=cache is not None,
        )
        return cls(
            settings=settings,
            embedder=embedder,
            vector_store=vector_store,
            indexing_service=indexing,
            ingestion_pipeline=ingestion,
            rag_pipeline=rag_pipeline,
            cache=cache,
            condenser=condenser,
            turn_router=turn_router,
            session_factory=session_factory,
            _engine=engine,
        )

    async def aclose(self) -> None:
        await self.embedder.aclose()
        await self.vector_store.aclose()
        if self.cache is not None:
            await self.cache.aclose()
        from sqlalchemy.ext.asyncio import AsyncEngine

        if isinstance(self._engine, AsyncEngine):
            await self._engine.dispose()
