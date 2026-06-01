"""Tests for the evaluation framework: pure metrics + harness over fakes."""

from __future__ import annotations

import math

from eval import metrics
from eval.dataset import CorpusDoc, Dataset, EvalExample, ExampleKind, load_dataset
from eval.harness import evaluate_generation, evaluate_retrieval, index_corpus

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.embedding.service import IndexingService
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from tests.helpers import ScriptedLLM

# -- pure metrics -------------------------------------------------------------


def test_recall_and_precision_at_k() -> None:
    relevant = {"a", "b"}
    ranked = ["a", "x", "b", "y"]
    assert metrics.recall_at_k(relevant, ranked, 1) == 0.5
    assert metrics.recall_at_k(relevant, ranked, 3) == 1.0
    assert metrics.precision_at_k(relevant, ranked, 2) == 0.5
    assert metrics.recall_at_k(set(), ranked, 3) == 0.0


def test_reciprocal_rank() -> None:
    assert metrics.reciprocal_rank({"b"}, ["a", "b", "c"]) == 0.5
    assert metrics.reciprocal_rank({"z"}, ["a", "b"]) == 0.0


def test_ndcg_perfect_and_partial() -> None:
    assert metrics.ndcg_at_k({"a", "b"}, ["a", "b", "c"], 3) == 1.0
    # One relevant item at rank 2: dcg = 1/log2(3), idcg = 1/log2(2) = 1.
    got = metrics.ndcg_at_k({"b"}, ["a", "b"], 2)
    assert math.isclose(got, (1 / math.log2(3)) / 1.0)


def test_mean_handles_empty() -> None:
    assert metrics.mean([]) == 0.0
    assert metrics.mean([1.0, 0.0]) == 0.5


# -- dataset loading ----------------------------------------------------------


def test_load_gold_dataset() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "eval" / "datasets" / "gold.json"
    ds = load_dataset(path)
    assert ds.corpus and ds.examples
    assert any(e.expect_fallback for e in ds.examples)
    assert any(e.kind is ExampleKind.PROMPT_INJECTION for e in ds.examples)


# -- harness over in-memory fakes --------------------------------------------


def _dataset() -> Dataset:
    return Dataset(
        name="t",
        corpus=[
            CorpusDoc(id="d1", text="the production deployment failed due to a database timeout"),
            CorpusDoc(id="d2", text="marketing launched a new summer campaign for signups"),
        ],
        examples=[
            EvalExample(
                id="e1",
                query="why did the deployment fail database timeout",
                relevant_ids={"d1"},
                expected_substrings=["timeout"],
                kind=ExampleKind.NORMAL,
            ),
        ],
    )


async def test_evaluate_retrieval_ranks_relevant_first() -> None:
    store = InMemoryVectorStore()
    indexing = IndexingService(
        SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    ds = _dataset()
    assert await index_corpus(indexing, ds) >= 2

    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, RetrievalSettings())
    report = await evaluate_retrieval(retriever, ds.examples, k_values=[1, 3])
    assert report.n == 1
    assert report.recall[1] == 1.0
    assert report.mrr == 1.0


async def test_evaluate_generation_scores_grounded_answer_and_fallback() -> None:
    store = InMemoryVectorStore()
    indexing = IndexingService(
        SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    ds = _dataset()
    # Add a missing-context example routed to an empty tenant so retrieval is empty.
    ds.examples.append(
        EvalExample(
            id="e2",
            query="what is the parental leave policy",
            kind=ExampleKind.MISSING_CONTEXT,
            expect_fallback=True,
            tenant_id="empty",
        )
    )
    await index_corpus(indexing, ds)

    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    reranker = IdentityReranker()
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    pipeline = RagPipeline(retriever, reranker, ConstrainedGenerator(llm), settings)

    report = await evaluate_generation(pipeline, retriever, reranker, ds.examples)
    assert report.citation_correctness == 1.0
    assert report.faithfulness == 1.0
    assert report.hallucination_rate == 0.0
    assert report.fallback_accuracy == 1.0  # the missing-context query declined
    assert report.answer_match == 1.0


async def test_generation_flags_unsupported_assertion_as_hallucination() -> None:
    store = InMemoryVectorStore()
    indexing = IndexingService(
        SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store
    )
    ds = _dataset()
    # Force the missing-context example to a tenant WITH data and an LLM that answers anyway.
    ds.examples = [
        EvalExample(
            id="bad",
            query="why did the deployment fail database timeout",
            kind=ExampleKind.MISSING_CONTEXT,
            expect_fallback=True,
        )
    ]
    await index_corpus(indexing, ds)

    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    reranker = IdentityReranker()
    # Non-fallback answer when the example expected a decline → counted as hallucination.
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    pipeline = RagPipeline(retriever, reranker, ConstrainedGenerator(llm), settings)

    report = await evaluate_generation(pipeline, retriever, reranker, ds.examples)
    assert report.hallucination_rate == 1.0
    assert report.fallback_accuracy == 0.0


def test_insufficient_sentinel_is_not_double_counted() -> None:
    # Sanity: the generator's INSUFFICIENT sentinel validates cleanly (no uncited claim).
    from rag.generation.citations import validate

    assert validate(INSUFFICIENT_EVIDENCE, []).is_valid
