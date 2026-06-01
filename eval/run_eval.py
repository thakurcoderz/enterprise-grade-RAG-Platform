"""Eval CLI (PRD §6). Run retrieval (always) and generation (``--live``) metrics.

Examples::

    # Deterministic retrieval eval with in-memory fakes (no API keys needed):
    python -m eval.run_eval

    # Full retrieval + generation eval against real OpenRouter + Pinecone:
    python -m eval.run_eval --live --assert-targets

``--assert-targets`` exits non-zero if the PRD acceptance thresholds aren't met, so this
doubles as a CI/nightly gate.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from eval.dataset import Dataset, load_dataset
from eval.harness import (
    EvalReport,
    evaluate_generation,
    evaluate_retrieval,
    format_report,
    index_corpus,
)
from rag.chunking.semantic import SemanticChunker
from rag.config import get_settings
from rag.embedding.service import IndexingService, namespace_for
from rag.generation.generator import ConstrainedGenerator
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline

_DATASET_DIR = Path(__file__).parent / "datasets"
_DEFAULT_DATASETS = [_DATASET_DIR / "gold.json", _DATASET_DIR / "adversarial.json"]


def _retarget(dataset: Dataset, tenant_id: str) -> None:
    """Pin every corpus doc + example to one tenant so live runs stay namespace-isolated."""
    for doc in dataset.corpus:
        doc.tenant_id = tenant_id
    for ex in dataset.examples:
        ex.tenant_id = tenant_id


async def _eval_fake(dataset: Dataset, k_values: list[int]) -> EvalReport:
    """Deterministic retrieval-only eval using in-memory fakes (no generation)."""
    store = InMemoryVectorStore()
    indexing = IndexingService(
        SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    await index_corpus(indexing, dataset)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, get_settings().retrieval)
    retrieval = await evaluate_retrieval(retriever, dataset.examples, k_values=k_values)
    return EvalReport(name=dataset.name, retrieval=retrieval)


async def _eval_live(dataset: Dataset, k_values: list[int]) -> EvalReport:
    """Full retrieval + generation eval against the real providers."""
    from rag.bootstrap import build_reranker, build_sparse_encoder
    from rag.providers.openrouter import OpenRouterClient
    from rag.providers.pinecone_store import PineconeVectorStore

    settings = get_settings()
    tenant = f"eval-{uuid.uuid4().hex[:8]}"
    _retarget(dataset, tenant)

    embedder = OpenRouterClient(settings.openrouter)
    store = PineconeVectorStore(settings.pinecone, dimension=settings.openrouter.embedding_dim)
    sparse = build_sparse_encoder(settings)
    reranker = build_reranker(settings)
    chunk_ids: list[str] = []
    try:
        await store.ensure_index()
        indexing = IndexingService(SemanticChunker(), embedder, store, sparse_encoder=sparse)
        for doc in dataset.corpus:
            written = await indexing.index_document(doc.to_document())
            chunk_ids.extend(c.chunk_id for c in written)

        retriever = HybridRetriever(embedder, store, settings.retrieval, sparse_encoder=sparse)
        pipeline = RagPipeline(
            retriever, reranker, ConstrainedGenerator(embedder), settings.retrieval
        )
        # Wait for serverless indexing to settle before scoring.
        await _await_index(retriever, dataset, tenant)

        retrieval = await evaluate_retrieval(retriever, dataset.examples, k_values=k_values)
        generation = await evaluate_generation(
            pipeline,
            retriever,
            reranker,
            dataset.examples,
            rerank_top_n=settings.retrieval.rerank_top_n,
        )
        return EvalReport(name=dataset.name, retrieval=retrieval, generation=generation)
    finally:
        if chunk_ids:
            await store.delete(chunk_ids, namespace=namespace_for(tenant))
        await embedder.aclose()
        await store.aclose()


async def _await_index(retriever: HybridRetriever, dataset: Dataset, tenant: str) -> None:
    probe = dataset.examples[0].query
    for _ in range(20):
        if await retriever.retrieve(probe, tenant_id=tenant):
            return
        await asyncio.sleep(1)


async def _main(args: argparse.Namespace) -> int:
    k_values = sorted(args.k)
    reports: list[EvalReport] = []
    for path in args.datasets:
        dataset = load_dataset(path)
        report = await (_eval_live if args.live else _eval_fake)(dataset, k_values)
        reports.append(report)
        print(format_report(report))
        print()

    all_met = all(r.meets_targets() for r in reports)
    if args.assert_targets and not all_met:
        print("FAIL: one or more datasets did not meet PRD targets.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG evaluation metrics.")
    parser.add_argument(
        "--datasets", nargs="+", default=_DEFAULT_DATASETS, help="Dataset JSON paths."
    )
    parser.add_argument("--live", action="store_true", help="Use real providers + generation.")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10], help="K values.")
    parser.add_argument(
        "--assert-targets", action="store_true", help="Exit non-zero if targets are unmet."
    )
    return asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
