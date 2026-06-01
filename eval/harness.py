"""Evaluation harness: index a corpus, then score retrieval and generation.

Retrieval scoring is deterministic and provider-agnostic. Generation scoring re-derives the
candidate context (retrieve + rerank) and validates the produced answer's citations against
it, then classifies each example by its expected behavior (answer vs. decline).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from eval import metrics
from eval.dataset import Dataset, EvalExample
from rag.domain.models import RetrievedChunk
from rag.embedding.service import IndexingService
from rag.generation.citations import validate
from rag.providers.reranker import Reranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline

DEFAULT_K_VALUES = (1, 3, 5, 10)

# PRD §6 acceptance targets.
TARGET_RECALL_AT_10 = 0.90
TARGET_CITATION_CORRECTNESS = 0.95
TARGET_HALLUCINATION_RATE = 0.02


@dataclass(slots=True)
class RetrievalReport:
    n: int
    recall: dict[int, float]
    precision: dict[int, float]
    ndcg: dict[int, float]
    mrr: float


@dataclass(slots=True)
class GenerationReport:
    n: int
    citation_correctness: float
    faithfulness: float
    hallucination_rate: float
    fallback_accuracy: float
    answer_match: float


@dataclass(slots=True)
class EvalReport:
    name: str
    retrieval: RetrievalReport
    generation: GenerationReport | None = None
    failures: list[str] = field(default_factory=list)

    def meets_targets(self) -> bool:
        ok = self.retrieval.recall.get(10, 0.0) >= TARGET_RECALL_AT_10
        if self.generation is not None:
            ok = ok and self.generation.citation_correctness >= TARGET_CITATION_CORRECTNESS
            ok = ok and self.generation.hallucination_rate <= TARGET_HALLUCINATION_RATE
        return ok


async def index_corpus(indexing: IndexingService, dataset: Dataset) -> int:
    """Embed + upsert every corpus document; returns the number of chunks written."""
    chunks = 0
    for doc in dataset.corpus:
        written = await indexing.index_document(doc.to_document())
        chunks += len(written)
    return chunks


def _ranked_doc_ids(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Document ids in retrieval order, de-duplicated by first appearance."""
    seen: list[str] = []
    for rc in chunks:
        doc_id = rc.chunk.document_id
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


async def evaluate_retrieval(
    retriever: HybridRetriever,
    examples: Sequence[EvalExample],
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> RetrievalReport:
    judged = [e for e in examples if e.relevant_ids]
    top_k = max(k_values)
    recalls: dict[int, list[float]] = {k: [] for k in k_values}
    precisions: dict[int, list[float]] = {k: [] for k in k_values}
    ndcgs: dict[int, list[float]] = {k: [] for k in k_values}
    rrs: list[float] = []

    for ex in judged:
        chunks = await retriever.retrieve(
            ex.query, tenant_id=ex.tenant_id, top_k=top_k, access_roles=ex.access_roles
        )
        ranked = _ranked_doc_ids(chunks)
        for k in k_values:
            recalls[k].append(metrics.recall_at_k(ex.relevant_ids, ranked, k))
            precisions[k].append(metrics.precision_at_k(ex.relevant_ids, ranked, k))
            ndcgs[k].append(metrics.ndcg_at_k(ex.relevant_ids, ranked, k))
        rrs.append(metrics.reciprocal_rank(ex.relevant_ids, ranked))

    return RetrievalReport(
        n=len(judged),
        recall={k: metrics.mean(v) for k, v in recalls.items()},
        precision={k: metrics.mean(v) for k, v in precisions.items()},
        ndcg={k: metrics.mean(v) for k, v in ndcgs.items()},
        mrr=metrics.mean(rrs),
    )


async def evaluate_generation(
    pipeline: RagPipeline,
    retriever: HybridRetriever,
    reranker: Reranker,
    examples: Sequence[EvalExample],
    *,
    rerank_top_n: int = 8,
) -> GenerationReport:
    citation_ok: list[float] = []
    grounded: list[float] = []
    answer_match: list[float] = []
    fallback_hits: list[float] = []
    hallucinations = 0

    for ex in examples:
        retrieved = await retriever.retrieve(
            ex.query, tenant_id=ex.tenant_id, access_roles=ex.access_roles
        )
        reranked = await reranker.rerank(ex.query, retrieved, top_n=rerank_top_n)
        answer = await pipeline.answer(
            ex.query, tenant_id=ex.tenant_id, access_roles=ex.access_roles
        )
        answered = not answer.is_fallback
        validation = validate(answer.text, reranked)
        is_grounded = validation.is_valid

        if ex.expect_fallback:
            fallback_hits.append(1.0 if answer.is_fallback else 0.0)
            if answered:  # asserted content when it should have declined
                hallucinations += 1
            continue

        if answered:
            grounded.append(1.0 if is_grounded else 0.0)
            citation_ok.append(
                1.0 if (answer.citations and not validation.invalid_tags and is_grounded) else 0.0
            )
            if not is_grounded:  # uncited or fabricated-tag claims
                hallucinations += 1
        if ex.expected_substrings:
            text = answer.text.lower()
            answer_match.append(
                1.0 if all(s.lower() in text for s in ex.expected_substrings) else 0.0
            )

    return GenerationReport(
        n=len(examples),
        citation_correctness=metrics.mean(citation_ok),
        faithfulness=metrics.mean(grounded),
        hallucination_rate=(hallucinations / len(examples)) if examples else 0.0,
        fallback_accuracy=metrics.mean(fallback_hits),
        answer_match=metrics.mean(answer_match),
    )


def format_report(report: EvalReport) -> str:
    r = report.retrieval
    lines = [
        f"== Eval: {report.name} ==",
        f"Retrieval (n={r.n}):",
        "  Recall@K:    " + "  ".join(f"@{k}={r.recall[k]:.3f}" for k in sorted(r.recall)),
        "  Precision@K: " + "  ".join(f"@{k}={r.precision[k]:.3f}" for k in sorted(r.precision)),
        "  nDCG@K:      " + "  ".join(f"@{k}={r.ndcg[k]:.3f}" for k in sorted(r.ndcg)),
        f"  MRR:         {r.mrr:.3f}",
    ]
    if report.generation is not None:
        g = report.generation
        lines += [
            f"Generation (n={g.n}):",
            f"  Citation correctness: {g.citation_correctness:.3f}",
            f"  Faithfulness:         {g.faithfulness:.3f}",
            f"  Hallucination rate:   {g.hallucination_rate:.3f}",
            f"  Fallback accuracy:    {g.fallback_accuracy:.3f}",
            f"  Answer match:         {g.answer_match:.3f}",
        ]
    lines.append(f"Targets met: {report.meets_targets()}")
    return "\n".join(lines)
