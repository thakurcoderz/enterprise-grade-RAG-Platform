"""Pure ranking + aggregation metrics (no numpy/ragas dependency).

All functions operate on stable document keys (rank-ordered ``ranked`` vs the ``relevant``
judgment set), so they're trivially unit-testable and deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def recall_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    """Fraction of relevant items found in the top-k (0 when nothing is relevant)."""
    if not relevant:
        return 0.0
    hits = sum(1 for doc in ranked[:k] if doc in relevant)
    return hits / len(relevant)


def precision_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    """Fraction of the top-k that are relevant."""
    if k <= 0:
        return 0.0
    hits = sum(1 for doc in ranked[:k] if doc in relevant)
    return hits / k


def reciprocal_rank(relevant: set[str], ranked: Sequence[str]) -> float:
    """1 / rank of the first relevant hit (0 if none)."""
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def _dcg(gains: Iterable[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    """Normalized DCG at k with binary relevance gains."""
    if not relevant:
        return 0.0
    gains = [1.0 if doc in relevant else 0.0 for doc in ranked[:k]]
    ideal = [1.0] * min(len(relevant), k)
    idcg = _dcg(ideal)
    return _dcg(gains) / idcg if idcg > 0 else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
