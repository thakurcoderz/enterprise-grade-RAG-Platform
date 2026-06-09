"""Tests for admin retrieval-diagnostics: pipeline logic + route admin-gating."""

from __future__ import annotations

import httpx
from fastapi import FastAPI

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from tests.conftest import auth_headers
from tests.helpers import ScriptedLLM


def _doc(text: str, *, access_policy: list[str]) -> Document:
    meta = DocumentMetadata(
        source=SourceType.PLAINTEXT,
        tenant_id="demo",
        access_policy=access_policy,
        source_uri=f"file://{text[:12]}",
    )
    return Document(text=text, content_hash=compute_content_hash(text), metadata=meta)


async def _seeded_pipeline() -> RagPipeline:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(
        _doc("public runbook about checkout timeout rollback", access_policy=[])
    )
    await svc.index_document(
        _doc("confidential eng headcount and salary bands", access_policy=["eng"])
    )
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(
        retriever, IdentityReranker(), ConstrainedGenerator(ScriptedLLM(["x"])), settings
    )


async def test_diagnose_distinguishes_access_filtered() -> None:
    pipeline = await _seeded_pipeline()
    q = "eng headcount and checkout rollback"

    diag = await pipeline.diagnose_retrieval(q, tenant_id="demo", simulate_roles=["editor"])
    assert diag.total_in_tenant == 2  # both docs match the tenant unfiltered
    assert diag.visible == 1  # editor can only see the public one
    assert diag.blocked == 1
    assert diag.blocking_policies == ["eng"]
    assert diag.blocked_sources  # the restricted doc's source surfaces (admin-only)

    # Admin (no role filter) sees everything → nothing blocked.
    diag_admin = await pipeline.diagnose_retrieval(q, tenant_id="demo", simulate_roles=None)
    assert diag_admin.blocked == 0
    assert diag_admin.visible == diag_admin.total_in_tenant == 2


async def test_diagnostics_route_requires_admin(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.rag_pipeline = await _seeded_pipeline()
    resp = await client.post(
        "/admin/retrieval-diagnostics",
        json={"query": "anything", "simulate_roles": ["editor"]},
        headers=auth_headers(tenant_id="demo", roles=["editor"]),
    )
    assert resp.status_code == 403


async def test_diagnostics_route_admin_explains_block(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    app.state.rag_pipeline = await _seeded_pipeline()
    resp = await client.post(
        "/admin/retrieval-diagnostics",
        json={"query": "eng headcount and checkout rollback", "simulate_roles": ["editor"]},
        headers=auth_headers(tenant_id="demo", is_admin=True),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_in_tenant"] == 2
    assert body["visible"] == 1
    assert body["blocked"] == 1
    assert body["blocking_policies"] == ["eng"]
