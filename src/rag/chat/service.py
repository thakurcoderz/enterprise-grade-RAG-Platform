"""Chat turn orchestration: condense → retrieve/generate → persist.

Reuses :class:`~rag.retrieval.pipeline.RagPipeline` unchanged. The user message is persisted
with the *raw* text the user typed; retrieval uses the *condensed* standalone query.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rag.generation.condense import QuestionCondenser
from rag.retrieval.pipeline import RagPipeline


def title_for(first_user_message: str, *, max_len: int = 60) -> str:
    """Short conversation title from the first user message (no LLM call)."""
    text = " ".join(first_user_message.split())
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(" ", 1)[0]
    return cut or text[:max_len]


class _Repo(Protocol):
    async def messages(self, conversation_id: str) -> Any: ...
    async def add_message(self, conversation_id: str, *, role: str, content: str,
                          citations: list[dict[str, Any]] | None = ...,
                          confidence: dict[str, Any] | None = ...,
                          is_fallback: bool = ...) -> Any: ...


@dataclass(slots=True)
class TurnResult:
    role: str
    content: str
    citations: list[dict[str, Any]]
    confidence: dict[str, Any] | None
    is_fallback: bool


async def run_turn(
    repo: _Repo,
    condenser: QuestionCondenser,
    pipeline: RagPipeline,
    *,
    conversation_id: str,
    tenant_id: str,
    access_roles: Sequence[str] | None,
    text: str,
    trace_id: str | None,
) -> TurnResult:
    prior = await repo.messages(conversation_id)
    history = [(m.role, m.content) for m in prior]

    await repo.add_message(conversation_id, role="user", content=text)

    standalone = await condenser.condense(history, text)
    answer = await pipeline.answer(
        standalone, tenant_id=tenant_id, access_roles=access_roles, trace_id=trace_id
    )

    citations = [c.model_dump() for c in answer.citations]
    confidence = answer.confidence.model_dump() if answer.confidence else None
    await repo.add_message(
        conversation_id,
        role="assistant",
        content=answer.text,
        citations=citations,
        confidence=confidence,
        is_fallback=answer.is_fallback,
    )
    return TurnResult(
        role="assistant",
        content=answer.text,
        citations=citations,
        confidence=confidence,
        is_fallback=answer.is_fallback,
    )
