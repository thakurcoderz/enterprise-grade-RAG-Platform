"""History-aware question condensing.

Rewrites a follow-up question + recent turns into a single standalone query so retrieval
works on an elliptical follow-up ("and its limits?"). One cheap LLM call; on no history it
short-circuits, and on any provider error it returns the raw question so a condense failure
never fails the turn.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.observability.logging import get_logger
from rag.providers.base import LLMProvider

_logger = get_logger("generation.condense")

_SYSTEM = (
    "You rewrite a user's follow-up question into a fully self-contained question. "
    "Resolve pronouns and ellipsis using the conversation. Output ONLY the rewritten "
    "question, with no preamble."
)


class QuestionCondenser:
    def __init__(self, llm: LLMProvider, *, history_turns: int = 6, max_tokens: int = 128) -> None:
        self._llm = llm
        self._history_turns = history_turns
        self._max_tokens = max_tokens

    async def condense(self, history: Sequence[tuple[str, str]], question: str) -> str:
        if not history:
            return question
        recent = history[-self._history_turns :]
        transcript = "\n".join(f"{role}: {content}" for role, content in recent)
        user = f"Conversation:\n{transcript}\n\nFollow-up: {question}\n\nStandalone question:"
        try:
            out = await self._llm.complete(system=_SYSTEM, user=user, max_tokens=self._max_tokens)
            rewritten = out.strip()
            return rewritten or question
        except Exception as exc:  # noqa: BLE001 - never fail a turn on a condense error
            _logger.warning("condense_failed", error=str(exc))
            return question
