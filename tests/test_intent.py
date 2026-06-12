"""Turn-intent router: classifier, responder, and the TurnRouter facade."""

from __future__ import annotations

from rag.chat.intent import ConversationalResponder, Intent, IntentClassifier, TurnRouter
from tests.helpers import ScriptedLLM


async def test_classifier_returns_conversational_for_greeting() -> None:
    clf = IntentClassifier(ScriptedLLM(["CONVERSATIONAL"]))
    assert await clf.classify([], "Hoola amigos") is Intent.CONVERSATIONAL


async def test_classifier_returns_knowledge_for_question() -> None:
    clf = IntentClassifier(ScriptedLLM(["KNOWLEDGE"]))
    assert await clf.classify([], "why did the deployment fail?") is Intent.KNOWLEDGE


async def test_classifier_unparseable_output_defaults_to_knowledge() -> None:
    clf = IntentClassifier(ScriptedLLM(["maybe?"]))
    assert await clf.classify([], "anything") is Intent.KNOWLEDGE


async def test_classifier_provider_error_defaults_to_knowledge() -> None:
    class _Boom(ScriptedLLM):
        async def complete(
            self,
            *,
            system: str,
            user: str,
            temperature: float = 0.0,
            max_tokens: int | None = None,
        ) -> str:
            raise RuntimeError("provider down")

    clf = IntentClassifier(_Boom([]))
    assert await clf.classify([], "Hoola amigos") is Intent.KNOWLEDGE


async def test_classifier_token_budget_meets_provider_minimum() -> None:
    # OpenAI/Azure reject max_output_tokens < 16 (400: integer_below_min_value). A smaller
    # budget fails every classify call and silently routes all turns to KNOWLEDGE (issue #8).
    captured: dict[str, int | None] = {}

    class _Recorder(ScriptedLLM):
        async def complete(
            self,
            *,
            system: str,
            user: str,
            temperature: float = 0.0,
            max_tokens: int | None = None,
        ) -> str:
            captured["max_tokens"] = max_tokens
            return await super().complete(
                system=system, user=user, temperature=temperature, max_tokens=max_tokens
            )

    clf = IntentClassifier(_Recorder(["CONVERSATIONAL"]))
    await clf.classify([], "Hola amigos")
    assert captured["max_tokens"] is not None
    assert captured["max_tokens"] >= 16


async def test_classifier_passes_recent_history() -> None:
    llm = ScriptedLLM(["CONVERSATIONAL"])
    clf = IntentClassifier(llm)
    await clf.classify([("user", "thanks!"), ("assistant", "you're welcome")], "yes")
    system, user = llm.calls[-1]
    assert "thanks!" in user  # history is included in the prompt


async def test_responder_returns_reply() -> None:
    r = ConversationalResponder(ScriptedLLM(["Hey there! How can I help?"]))
    assert await r.respond([], "hi") == "Hey there! How can I help?"


async def test_responder_streams_reply_reconstructing_text() -> None:
    r = ConversationalResponder(ScriptedLLM(["Hey there friend"]))
    parts = [tok async for tok in r.respond_stream([], "hi")]
    assert "".join(parts) == "Hey there friend"


async def test_responder_falls_back_to_static_reply_on_error() -> None:
    class _Boom(ScriptedLLM):
        async def complete(
            self,
            *,
            system: str,
            user: str,
            temperature: float = 0.0,
            max_tokens: int | None = None,
        ) -> str:
            raise RuntimeError("down")

    r = ConversationalResponder(_Boom([]))
    assert "help you find answers" in await r.respond([], "hi")


async def test_responder_stream_falls_back_to_static_reply_on_error() -> None:
    class _Boom(ScriptedLLM):
        async def complete_stream(
            self,
            *,
            system: str,
            user: str,
            temperature: float = 0.0,
            max_tokens: int | None = None,
        ):
            raise RuntimeError("down")
            yield ""  # pragma: no cover - unreachable, makes this an async generator

    r = ConversationalResponder(_Boom([]))
    parts = [tok async for tok in r.respond_stream([], "hi")]
    assert "help you find answers" in "".join(parts)


async def test_responder_mid_stream_error_keeps_partial_without_fallback() -> None:
    class _BoomAfterOne(ScriptedLLM):
        async def complete_stream(
            self,
            *,
            system: str,
            user: str,
            temperature: float = 0.0,
            max_tokens: int | None = None,
        ):
            yield "Hey "
            raise RuntimeError("down mid-stream")

    r = ConversationalResponder(_BoomAfterOne([]))
    parts = [tok async for tok in r.respond_stream([], "hi")]
    # The fallback must never be spliced after partial text.
    assert parts == ["Hey "]


async def test_router_classify_delegates() -> None:
    router = TurnRouter(ScriptedLLM(["CONVERSATIONAL"]))
    assert await router.classify([], "hi") is Intent.CONVERSATIONAL


async def test_router_respond_stream_delegates() -> None:
    router = TurnRouter(ScriptedLLM(["CONVERSATIONAL", "Hey there"]))
    assert await router.classify([], "hi") is Intent.CONVERSATIONAL
    parts = [tok async for tok in router.respond_stream([], "hi")]
    assert "".join(parts) == "Hey there"
