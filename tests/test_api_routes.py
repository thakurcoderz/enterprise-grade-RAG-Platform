"""API tests for /query and /ingest with fake pipelines injected on app.state."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.normalize import compute_content_hash
from rag.ingestion.pipeline import IngestionPipeline
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from tests.helpers import ScriptedLLM


async def _seed_pipeline() -> RagPipeline:
    store = InMemoryVectorStore()
    svc = IndexingService(
        SemanticChunker(target_tokens=64, min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    meta = DocumentMetadata(source=SourceType.PLAINTEXT)
    text = "the production deployment failed due to a database connection timeout"
    await svc.index_document(
        Document(text=text, content_hash=compute_content_hash(text), metadata=meta)
    )
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    return RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)


async def test_query_endpoint_returns_cited_answer(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    app.state.rag_pipeline = await _seed_pipeline()
    resp = await client.post("/query", json={"query": "why did the deployment fail?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_fallback"] is False
    assert "[C1]" in body["answer"]
    assert body["citations"]
    assert resp.headers["X-Trace-Id"]


async def test_query_validation_rejects_empty(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.rag_pipeline = await _seed_pipeline()
    resp = await client.post("/query", json={"query": ""})
    assert resp.status_code == 422  # pydantic min_length


@pytest.mark.integration
async def test_ingest_endpoint_persists_and_indexes(
    app: FastAPI,
    client: httpx.AsyncClient,
    pg_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    store = InMemoryVectorStore()
    indexing = IndexingService(
        SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    app.state.ingestion_pipeline = IngestionPipeline(
        pg_session_factory, chunker=indexing.index_document
    )

    payload = {
        "documents": [
            {
                "text": "Kubernetes pods were evicted due to memory pressure on the node.",
                "source_uri": "wiki://incident/eviction",
                "title": "Pod eviction incident",
                "access_policy": ["sre"],
            }
        ]
    }
    resp = await client.post("/ingest", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["created"] == 1
    assert body["chunks_written"] >= 1
    assert body["errors"] == []
