"""API tests for file-upload and URL ingestion endpoints."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.chunking.semantic import SemanticChunker
from rag.embedding.service import IndexingService
from rag.ingestion.pipeline import IngestionPipeline
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from tests.conftest import auth_headers

_MD = b"# Runbook\n\nWhen checkout times out, roll back the release and scale the pool.\n"


async def test_ingest_url_blocks_ssrf(app: FastAPI, client: httpx.AsyncClient) -> None:
    # Deps resolve, but the SSRF guard rejects a loopback URL before any fetch → 400.
    app.state.ingestion_pipeline = IngestionPipeline(None)  # type: ignore[arg-type]
    resp = await client.post(
        "/ingest/url",
        json={"urls": ["http://169.254.169.254/latest/meta-data/"]},
        headers=auth_headers(roles=["editor"]),
    )
    assert resp.status_code == 400


async def test_ingest_file_requires_auth(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.ingestion_pipeline = IngestionPipeline(None)  # type: ignore[arg-type]
    resp = await client.post(
        "/ingest/file", files={"files": ("a.md", _MD, "text/markdown")}
    )
    assert resp.status_code == 401


async def test_ingest_file_non_editor_cannot_set_access_policy(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    app.state.ingestion_pipeline = IngestionPipeline(None)  # type: ignore[arg-type]
    resp = await client.post(
        "/ingest/file",
        files={"files": ("a.md", _MD, "text/markdown")},
        data={"access_policy": "sre"},
        headers=auth_headers(roles=["viewer"]),
    )
    assert resp.status_code == 403


@pytest.mark.integration
async def test_ingest_file_extracts_and_indexes(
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

    resp = await client.post(
        "/ingest/file",
        files=[
            ("files", ("runbook.md", _MD, "text/markdown")),
            ("files", ("note.txt", b"deployment postmortem about database timeouts", "text/plain")),
        ],
        headers=auth_headers(roles=["editor"]),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["created"] == 2
    assert body["chunks_written"] >= 2
    assert body["errors"] == []
