"""Confidence scoring engine (PRD §4.6).

Estimates how trustworthy the retrieved evidence is for a query, as a 0..1 score combining
four factors over the top retrieved chunks:

* **semantic_alignment** — how strongly the best chunk matches the query (top retrieval
  score, clamped). The dominant signal.
* **retriever_agreement** — how many chunks corroborate the top hit (scores near the best)
  and whether both the dense and sparse legs contributed.
* **source_quality** — trust scores of the contributing documents.
* **freshness** — recency of the contributing documents (exponential age decay).

The weighted blend feeds the fallback policy: below ``confidence_threshold`` the pipeline
declines to answer rather than risk a weakly-grounded (hallucinated) response.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from rag.domain.models import ConfidenceScore, RetrievedChunk


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass(frozen=True, slots=True)
class ConfidenceWeights:
    semantic_alignment: float = 0.40
    retriever_agreement: float = 0.20
    source_quality: float = 0.25
    freshness: float = 0.15


class ConfidenceScorer:
    def __init__(
        self,
        *,
        weights: ConfidenceWeights | None = None,
        top_n: int = 5,
        freshness_halflife_days: float = 180.0,
    ) -> None:
        self._w = weights or ConfidenceWeights()
        self._top_n = top_n
        self._halflife = freshness_halflife_days

    def score(self, chunks: Sequence[RetrievedChunk]) -> ConfidenceScore:
        if not chunks:
            return ConfidenceScore(
                value=0.0,
                freshness=0.0,
                source_quality=0.0,
                retriever_agreement=0.0,
                semantic_alignment=0.0,
            )

        top = list(chunks[: self._top_n])
        top_score = max(c.score for c in chunks)

        alignment = _clamp(top_score)
        agreement = self._agreement(chunks, top_score)
        source_quality = sum(c.chunk.metadata.trust_score for c in top) / len(top)
        freshness = sum(self._freshness(c) for c in top) / len(top)

        value = (
            self._w.semantic_alignment * alignment
            + self._w.retriever_agreement * agreement
            + self._w.source_quality * source_quality
            + self._w.freshness * freshness
        )
        return ConfidenceScore(
            value=_clamp(value),
            freshness=_clamp(freshness),
            source_quality=_clamp(source_quality),
            retriever_agreement=_clamp(agreement),
            semantic_alignment=_clamp(alignment),
        )

    def _agreement(self, chunks: Sequence[RetrievedChunk], top_score: float) -> float:
        """Corroboration: chunks scoring near the top, boosted if both legs contributed."""
        if top_score <= 0:
            return 0.0
        corroborating = sum(1 for c in chunks if c.score >= 0.6 * top_score)
        corroboration = _clamp(corroborating / 3.0)
        # Both dense + sparse contributing is a mild positive signal.
        legs = max((len(set(c.retrievers)) for c in chunks), default=1)
        leg_factor = 1.0 if legs >= 2 else 0.8
        return _clamp(corroboration * leg_factor)

    def _freshness(self, chunk: RetrievedChunk) -> float:
        updated = chunk.chunk.metadata.updated_at
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        age_days = max(0.0, (datetime.now(UTC) - updated).total_seconds() / 86400.0)
        return math.exp(-math.log(2) * age_days / self._halflife)
