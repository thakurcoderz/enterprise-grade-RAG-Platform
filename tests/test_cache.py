"""Tests for the caching layer: cache primitives, embedding memoization, response cache."""

from __future__ import annotations

from rag.caching import bump_corpus_version, corpus_version, response_cache_key
from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.normalize import compute_content_hash
from rag.providers.cache import CachingEmbeddingProvider, InMemoryCache
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from tests.helpers import ScriptedLLM


async def test_inmemory_cache_roundtrip_and_incr() -> None:
    cache = InMemoryCache()
    assert await cache.get("missing") is None
    await cache.set("k", "v")
    assert await cache.get("k") == "v"
    await cache.delete("k")
    assert await cache.get("k") is None
    assert await cache.incr("c") == 1
    assert await cache.incr("c") == 2


async def test_inmemory_cache_json_helpers() -> None:
    cache = InMemoryCache()
    await cache.set_json("j", {"a": [1, 2, 3]})
    assert await cache.get_json("j") == {"a": [1, 2, 3]}


class CountingEmbedder(HashEmbeddingProvider):
    """HashEmbeddingProvider that records how many texts it actually embedded."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim=dim)
        self.embedded = 0

    async def embed(self, texts):  # type: ignore[no-untyped-def]
        self.embedded += len(texts)
        return await super().embed(texts)


async def test_caching_embedding_provider_memoizes() -> None:
    inner = CountingEmbedder()
    cached = CachingEmbeddingProvider(inner, InMemoryCache(), ttl_seconds=60)

    first = await cached.embed(["alpha", "beta"])
    assert inner.embedded == 2
    second = await cached.embed(["alpha", "beta"])
    assert inner.embedded == 2  # both served from cache
    assert first == second

    # Only the novel text is embedded on a partial-miss batch.
    await cached.embed(["alpha", "gamma"])
    assert inner.embedded == 3


async def test_corpus_version_counter() -> None:
    cache = InMemoryCache()
    assert await corpus_version(cache, "t1") == 0
    assert await bump_corpus_version(cache, "t1") == 1
    assert await corpus_version(cache, "t1") == 1
    # Tenants are isolated.
    assert await corpus_version(cache, "t2") == 0


def test_response_cache_key_distinguishes_inputs() -> None:
    base: dict[str, object] = {
        "tenant_id": "t1",
        "query": "why did it fail?",
        "access_roles": ["sre"],
        "embedding_version": "emb-v1",
        "corpus_version": 1,
    }
    k = response_cache_key(**base)  # type: ignore[arg-type]
    # Same inputs (with whitespace/case noise) → same key.
    assert k == response_cache_key(**{**base, "query": "  Why did it fail?  "})  # type: ignore[arg-type]
    # Each axis changes the key.
    assert k != response_cache_key(**{**base, "tenant_id": "t2"})  # type: ignore[arg-type]
    assert k != response_cache_key(**{**base, "access_roles": None})  # type: ignore[arg-type]
    assert k != response_cache_key(**{**base, "embedding_version": "emb-v2"})  # type: ignore[arg-type]
    assert k != response_cache_key(**{**base, "corpus_version": 2})  # type: ignore[arg-type]


def _doc(text: str, tenant: str = "default") -> Document:
    meta = DocumentMetadata(source=SourceType.PLAINTEXT, tenant_id=tenant)
    return Document(text=text, content_hash=compute_content_hash(text), metadata=meta)


async def _pipeline(store: InMemoryVectorStore, llm: ScriptedLLM, cache: InMemoryCache):
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(
        retriever,
        IdentityReranker(),
        ConstrainedGenerator(llm),
        settings,
        cache=cache,
        response_ttl_seconds=60,
    )


async def test_pipeline_serves_repeated_query_from_cache() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the deployment failed due to a database timeout"))

    cache = InMemoryCache()
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    pipeline = await _pipeline(store, llm, cache)

    first = await pipeline.answer("why did the deployment fail?", trace_id="t-1")
    assert "[C1]" in first.text
    assert len(llm.calls) == 1

    # Second identical query is served from cache: the LLM is not called again,
    # but the live trace id is stamped onto the cached body.
    second = await pipeline.answer("why did the deployment fail?", trace_id="t-2")
    assert second.text == first.text
    assert len(llm.calls) == 1
    assert second.trace_id == "t-2"


async def test_corpus_bump_invalidates_cached_response() -> None:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the deployment failed due to a database timeout"))

    cache = InMemoryCache()
    llm = ScriptedLLM(
        [
            "The deployment failed due to a database timeout [C1].",
            "Updated: the deployment failed due to a database timeout [C1].",
        ]
    )
    pipeline = await _pipeline(store, llm, cache)

    await pipeline.answer("why did the deployment fail?")
    assert len(llm.calls) == 1

    # Simulate an ingest for this tenant invalidating cached answers.
    await bump_corpus_version(cache, "default")

    await pipeline.answer("why did the deployment fail?")
    assert len(llm.calls) == 2  # cache missed after the bump → regenerated
