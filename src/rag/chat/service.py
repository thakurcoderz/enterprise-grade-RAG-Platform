"""Chat turn orchestration: condense → retrieve/generate → persist.

Reuses :class:`~rag.retrieval.pipeline.RagPipeline` unchanged. The user message is persisted
with the *raw* text the user typed; retrieval uses the *condensed* standalone query.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rag.chat.intent import Intent, TurnRouter
from rag.domain.models import Answer
from rag.generation.condense import QuestionCondenser
from rag.retrieval.pipeline import RagPipeline
from rag.retrieval.stream import FinalEvent, StatusEvent, StreamEvent, TokenEvent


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
    router: TurnRouter,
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

    if await router.classify(history, text) is Intent.CONVERSATIONAL:
        reply = await router.respond(history, text)
        await repo.add_message(
            conversation_id, role="assistant", content=reply,
            citations=[], confidence=None, is_fallback=False,
        )
        return TurnResult(role="assistant", content=reply, citations=[],
                          confidence=None, is_fallback=False)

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


async def run_turn_stream(
    repo: _Repo,
    condenser: QuestionCondenser,
    pipeline: RagPipeline,
    router: TurnRouter,
    *,
    conversation_id: str,
    tenant_id: str,
    access_roles: Sequence[str] | None,
    text: str,
    trace_id: str | None,
) -> AsyncIterator[StreamEvent]:
    """Streamed turn: relay pipeline events, persist user + assistant messages.

    If the conversation already ends with an unanswered user message (the new-chat first
    turn, or a turn whose previous stream failed), that message *is* the current turn — we
    resume it instead of persisting a duplicate. Otherwise we persist ``text`` as the user
    turn before generating. The assistant message is persisted once, after ``FinalEvent``.
    Conversational turns (greetings, small-talk) are answered directly without retrieval.
    """
    prior = await repo.messages(conversation_id)
    if prior and prior[-1].role == "user":
        history = [(m.role, m.content) for m in prior[:-1]]
        user_text = prior[-1].content
    else:
        history = [(m.role, m.content) for m in prior]
        await repo.add_message(conversation_id, role="user", content=text)
        user_text = text

    if await router.classify(history, user_text) is Intent.CONVERSATIONAL:
        yield StatusEvent(phase="generating")
        parts: list[str] = []
        async for token in router.respond_stream(history, user_text):
            parts.append(token)
            yield TokenEvent(delta=token)
        reply = "".join(parts)
        yield FinalEvent(
            answer=Answer(
                query=user_text, text=reply, citations=[], confidence=None,
                is_fallback=False, trace_id=trace_id,
            )
        )
        await repo.add_message(
            conversation_id, role="assistant", content=reply,
            citations=[], confidence=None, is_fallback=False,
        )
        return

    standalone = await condenser.condense(history, user_text)

    final: Answer | None = None
    async for ev in pipeline.answer_stream(
        standalone, tenant_id=tenant_id, access_roles=access_roles, trace_id=trace_id
    ):
        if isinstance(ev, FinalEvent):
            final = ev.answer
        yield ev
    assert final is not None  # answer_stream always ends with FinalEvent

    await repo.add_message(
        conversation_id,
        role="assistant",
        content=final.text,
        citations=[c.model_dump() for c in final.citations],
        confidence=final.confidence.model_dump() if final.confidence else None,
        is_fallback=final.is_fallback,
    )
