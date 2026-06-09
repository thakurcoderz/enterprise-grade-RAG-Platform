"""Streaming pipeline events (PRD §3 — streamed query path).

The pipeline yields these in order: status phases, then live token deltas (grounded path
only), then exactly one terminal :class:`FinalEvent` carrying the assembled answer.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.domain.models import Answer


@dataclass(slots=True)
class StatusEvent:
    """A pipeline phase has started: ``retrieving`` | ``reranking`` | ``generating``."""

    phase: str


@dataclass(slots=True)
class TokenEvent:
    """A streamed fragment of the generated answer."""

    delta: str


@dataclass(slots=True)
class FinalEvent:
    """Terminal event: the canonical answer to persist and render."""

    answer: Answer


StreamEvent = StatusEvent | TokenEvent | FinalEvent
