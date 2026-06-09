"""Fallback policy for low-confidence / no-evidence queries (PRD §4.9).

Rather than risk a hallucinated answer, the pipeline returns the canonical insufficient-
evidence message plus actionable guidance (narrow, rephrase, add specifics). The confidence
score (when available) is attached so callers can see why the system declined.
"""

from __future__ import annotations

from rag.domain.models import Answer, ConfidenceScore
from rag.generation.prompts import INSUFFICIENT_EVIDENCE

# Appended to a grounded answer whose citations didn't fully validate. The answer is kept
# (the sources are shown alongside) but flagged so the reader verifies it — the soft-grounding
# counterpart to the hard "insufficient evidence" decline.
GROUNDING_CAVEAT = (
    "⚠️ Parts of this answer may not be fully supported by your sources — "
    "please verify against the citations below."
)

_NO_RESULTS_SUGGESTIONS = [
    "Try rephrasing the question using different keywords.",
    "Add specific names, identifiers, or dates to narrow the search.",
]

_LOW_CONFIDENCE_SUGGESTIONS = [
    "Narrow the question to a single, specific topic.",
    "Include exact terms (service names, error codes, document titles) if you know them.",
    "The available sources may not cover this; consult an authoritative owner.",
]


def no_results_answer(query: str, *, trace_id: str | None = None) -> Answer:
    """Nothing retrieved at all."""
    return Answer(
        query=query,
        text=INSUFFICIENT_EVIDENCE,
        is_fallback=True,
        suggestions=list(_NO_RESULTS_SUGGESTIONS),
        trace_id=trace_id,
    )


def low_confidence_answer(
    query: str, confidence: ConfidenceScore, *, trace_id: str | None = None
) -> Answer:
    """Evidence retrieved but below the confidence threshold."""
    return Answer(
        query=query,
        text=INSUFFICIENT_EVIDENCE,
        confidence=confidence,
        is_fallback=True,
        suggestions=list(_LOW_CONFIDENCE_SUGGESTIONS),
        trace_id=trace_id,
    )
