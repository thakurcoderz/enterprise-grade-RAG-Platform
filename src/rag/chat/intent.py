"""Turn-intent routing for the chat console.

Classifies a chat turn as CONVERSATIONAL (greeting, thanks, small-talk, meta) or KNOWLEDGE
(a question answerable from the corpus). Conversational turns get a short friendly reply
from :class:`ConversationalResponder`; knowledge turns flow through the RAG pipeline. Both
units mirror :class:`~rag.generation.condense.QuestionCondenser`: one cheap LLM call, with
graceful degradation so a provider error never fails a turn.
"""

from __future__ import annotations

import enum
from collections.abc import AsyncIterator, Sequence

from rag.observability.logging import get_logger
from rag.providers.base import LLMProvider

_logger = get_logger("chat.intent")

_HISTORY_TURNS = 6


class Intent(enum.Enum):
    CONVERSATIONAL = "conversational"
    KNOWLEDGE = "knowledge"


def _transcript(history: Sequence[tuple[str, str]]) -> str:
    recent = history[-_HISTORY_TURNS:]
    return "\n".join(f"{role}: {content}" for role, content in recent)


_CLASSIFY_SYSTEM = (
    "You label a user's latest chat message as exactly one word: CONVERSATIONAL or "
    "KNOWLEDGE.\n"
    "CONVERSATIONAL = greetings, thanks, small-talk, or meta questions about you "
    "(e.g. 'hi', 'thanks!', 'what can you do?').\n"
    "KNOWLEDGE = anything that asks for information that would be looked up in the user's "
    "documents.\n"
    "If unsure, answer KNOWLEDGE. Output ONLY the single word."
)


class IntentClassifier:
    # Must stay >= 16: OpenAI/Azure reject smaller max_output_tokens outright (400),
    # which would fail every classify call and silently route all turns to KNOWLEDGE.
    # 32 also keeps "CONVERSATIONAL" from truncating mid-label on any tokenizer.
    def __init__(self, llm: LLMProvider, *, max_tokens: int = 32) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    async def classify(self, history: Sequence[tuple[str, str]], text: str) -> Intent:
        transcript = _transcript(history)
        user = (
            f"Conversation so far:\n{transcript}\n\nLatest message: {text}\n\nLabel:"
            if transcript
            else f"Latest message: {text}\n\nLabel:"
        )
        try:
            out = await self._llm.complete(
                system=_CLASSIFY_SYSTEM, user=user, max_tokens=self._max_tokens
            )
        except Exception as exc:  # noqa: BLE001 - never fail a turn on a classify error
            _logger.warning("intent_classify_failed", error=str(exc))
            return Intent.KNOWLEDGE
        return Intent.CONVERSATIONAL if "CONVERSATIONAL" in out.upper() else Intent.KNOWLEDGE


_RESPOND_SYSTEM = (
    "You are a friendly, concise assistant for a document-grounded Q&A product. "
    "The user's latest message is small-talk, a greeting, or a question about you — not a "
    "request for information from their documents. Reply warmly in one or two short "
    "sentences. Do NOT invent facts about their documents; if they actually want "
    "information, invite them to ask and say you'll look it up. No preamble, no citations."
)

_STATIC_REPLY = (
    "Hi! I'm here to help you find answers in your documents — what would you like to know?"
)


class ConversationalResponder:
    def __init__(self, llm: LLMProvider, *, max_tokens: int = 256) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    def _user_prompt(self, history: Sequence[tuple[str, str]], text: str) -> str:
        transcript = _transcript(history)
        return (
            f"Conversation so far:\n{transcript}\n\nLatest message: {text}\n\nReply:"
            if transcript
            else f"Latest message: {text}\n\nReply:"
        )

    async def respond(self, history: Sequence[tuple[str, str]], text: str) -> str:
        try:
            out = await self._llm.complete(
                system=_RESPOND_SYSTEM,
                user=self._user_prompt(history, text),
                max_tokens=self._max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - never fail a turn on a responder error
            _logger.warning("conversational_respond_failed", error=str(exc))
            return _STATIC_REPLY
        return out.strip() or _STATIC_REPLY

    async def respond_stream(
        self, history: Sequence[tuple[str, str]], text: str
    ) -> AsyncIterator[str]:
        yielded = False
        try:
            stream = self._llm.complete_stream(
                system=_RESPOND_SYSTEM,
                user=self._user_prompt(history, text),
                max_tokens=self._max_tokens,
            )
            async for delta in stream:
                yielded = True
                yield delta
        except Exception as exc:  # noqa: BLE001 - never fail a turn on a responder error
            _logger.warning("conversational_respond_failed", error=str(exc))
            if not yielded:  # mid-stream failure: keep partial text, never splice the fallback
                yield _STATIC_REPLY


class TurnRouter:
    """Composes the classifier and responder behind one injectable dependency."""

    def __init__(self, llm: LLMProvider) -> None:
        self._classifier = IntentClassifier(llm)
        self._responder = ConversationalResponder(llm)

    async def classify(self, history: Sequence[tuple[str, str]], text: str) -> Intent:
        return await self._classifier.classify(history, text)

    async def respond(self, history: Sequence[tuple[str, str]], text: str) -> str:
        return await self._responder.respond(history, text)

    def respond_stream(
        self, history: Sequence[tuple[str, str]], text: str
    ) -> AsyncIterator[str]:
        return self._responder.respond_stream(history, text)
