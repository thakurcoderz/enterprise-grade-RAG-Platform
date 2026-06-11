# Turn-Intent Router Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect whether a chat turn is conversational (greeting/thanks/small-talk) or a knowledge request, and answer conversational turns with a short friendly reply instead of the "insufficient evidence" decline.

**Architecture:** A new `src/rag/chat/intent.py` defines an `Intent` enum, an `IntentClassifier` (one cheap LLM call → `CONVERSATIONAL`/`KNOWLEDGE`, error → `KNOWLEDGE`), a `ConversationalResponder` (warm small-talk, streaming + non-streaming, error → static reply), and a thin `TurnRouter` facade composing both. `run_turn` / `run_turn_stream` classify the turn first: conversational turns are answered by the responder (no retrieval); knowledge turns flow through today's condense + RAG pipeline unchanged. Chat console only — `/query` is not touched.

**Tech Stack:** Python 3.12, async, pytest-asyncio (`asyncio_mode=auto`), FastAPI DI, `LLMProvider` abstraction, `ScriptedLLM` test helper.

**Spec:** `docs/superpowers/specs/2026-06-10-turn-intent-router-design.md`

---

## File Structure

- **Create** `src/rag/chat/intent.py` — `Intent`, `IntentClassifier`, `ConversationalResponder`, `TurnRouter`.
- **Modify** `src/rag/chat/service.py` — `run_turn` / `run_turn_stream` gain a `router: TurnRouter` parameter and branch on intent.
- **Modify** `src/rag/bootstrap.py` — build `TurnRouter`, add to `AppContext`.
- **Modify** `src/rag/api/app.py` — expose `turn_router` on `app.state`.
- **Modify** `src/rag/api/deps.py` — `get_turn_router` dependency.
- **Modify** `src/rag/api/routes/conversations.py` — inject the router into `post_message` and `stream_message`.
- **Tests:** `tests/test_intent.py` (new), and extend `tests/test_chat_stream.py`, `tests/test_chat_service.py`, `tests/test_conversations_stream_api.py`.

The classifier matches the `CONVERSATIONAL` keyword case-insensitively; **everything else (including unparseable output or any provider error) is `KNOWLEDGE`** — a real question is never silently dropped.

---

### Task 1: `Intent` enum + `IntentClassifier`

**Files:**
- Create: `src/rag/chat/intent.py`
- Test: `tests/test_intent.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_intent.py
"""Turn-intent router: classifier, responder, and the TurnRouter facade."""

from __future__ import annotations

from rag.chat.intent import Intent, IntentClassifier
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
        async def complete(self, *, system: str, user: str, temperature: float = 0.0,
                           max_tokens: int | None = None) -> str:
            raise RuntimeError("provider down")

    clf = IntentClassifier(_Boom([]))
    assert await clf.classify([], "Hoola amigos") is Intent.KNOWLEDGE


async def test_classifier_passes_recent_history() -> None:
    llm = ScriptedLLM(["CONVERSATIONAL"])
    clf = IntentClassifier(llm)
    await clf.classify([("user", "thanks!"), ("assistant", "you're welcome")], "yes")
    system, user = llm.calls[-1]
    assert "thanks!" in user  # history is included in the prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_intent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rag.chat.intent'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/rag/chat/intent.py
"""Turn-intent routing for the chat console.

Classifies a chat turn as CONVERSATIONAL (greeting, thanks, small-talk, meta) or KNOWLEDGE
(a question answerable from the corpus). Conversational turns get a short friendly reply
from :class:`ConversationalResponder`; knowledge turns flow through the RAG pipeline. Both
units mirror :class:`~rag.generation.condense.QuestionCondenser`: one cheap LLM call, with
graceful degradation so a provider error never fails a turn.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence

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
    def __init__(self, llm: LLMProvider, *, max_tokens: int = 4) -> None:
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_intent.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/rag/chat/intent.py tests/test_intent.py
git commit -m "feat(chat): intent classifier (conversational vs knowledge)"
```

---

### Task 2: `ConversationalResponder`

**Files:**
- Modify: `src/rag/chat/intent.py`
- Test: `tests/test_intent.py`

- [ ] **Step 1: Write the failing test (append to `tests/test_intent.py`)**

```python
from rag.chat.intent import ConversationalResponder


async def test_responder_returns_reply() -> None:
    r = ConversationalResponder(ScriptedLLM(["Hey there! How can I help?"]))
    assert await r.respond([], "hi") == "Hey there! How can I help?"


async def test_responder_streams_reply_reconstructing_text() -> None:
    r = ConversationalResponder(ScriptedLLM(["Hey there friend"]))
    parts = [tok async for tok in r.respond_stream([], "hi")]
    assert "".join(parts) == "Hey there friend"


async def test_responder_falls_back_to_static_reply_on_error() -> None:
    class _Boom(ScriptedLLM):
        async def complete(self, *, system: str, user: str, temperature: float = 0.0,
                           max_tokens: int | None = None) -> str:
            raise RuntimeError("down")

    r = ConversationalResponder(_Boom([]))
    assert "help you find answers" in await r.respond([], "hi")


async def test_responder_stream_falls_back_to_static_reply_on_error() -> None:
    class _Boom(ScriptedLLM):
        async def complete_stream(self, *, system: str, user: str, temperature: float = 0.0,
                                  max_tokens: int | None = None):
            raise RuntimeError("down")
            yield ""  # pragma: no cover - unreachable, makes this an async generator

    r = ConversationalResponder(_Boom([]))
    parts = [tok async for tok in r.respond_stream([], "hi")]
    assert "help you find answers" in "".join(parts)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_intent.py -k responder -v`
Expected: FAIL with `ImportError: cannot import name 'ConversationalResponder'`

- [ ] **Step 3: Write minimal implementation (append to `src/rag/chat/intent.py`)**

```python
from collections.abc import AsyncIterator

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
        try:
            stream = self._llm.complete_stream(
                system=_RESPOND_SYSTEM,
                user=self._user_prompt(history, text),
                max_tokens=self._max_tokens,
            )
            async for delta in stream:
                yield delta
        except Exception as exc:  # noqa: BLE001 - never fail a turn on a responder error
            _logger.warning("conversational_respond_failed", error=str(exc))
            yield _STATIC_REPLY
```

Move the `from collections.abc import AsyncIterator` import up beside the existing
`from collections.abc import Sequence` line (combine into
`from collections.abc import AsyncIterator, Sequence`) rather than mid-file.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_intent.py -k responder -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/rag/chat/intent.py tests/test_intent.py
git commit -m "feat(chat): conversational responder with static-reply fallback"
```

---

### Task 3: `TurnRouter` facade

**Files:**
- Modify: `src/rag/chat/intent.py`
- Test: `tests/test_intent.py`

- [ ] **Step 1: Write the failing test (append to `tests/test_intent.py`)**

```python
from rag.chat.intent import TurnRouter


async def test_router_classify_delegates() -> None:
    router = TurnRouter(ScriptedLLM(["CONVERSATIONAL"]))
    assert await router.classify([], "hi") is Intent.CONVERSATIONAL


async def test_router_respond_stream_delegates() -> None:
    router = TurnRouter(ScriptedLLM(["CONVERSATIONAL", "Hey there"]))
    assert await router.classify([], "hi") is Intent.CONVERSATIONAL
    parts = [tok async for tok in router.respond_stream([], "hi")]
    assert "".join(parts) == "Hey there"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_intent.py -k router -v`
Expected: FAIL with `ImportError: cannot import name 'TurnRouter'`

- [ ] **Step 3: Write minimal implementation (append to `src/rag/chat/intent.py`)**

```python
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
```

- [ ] **Step 4: Run full intent suite + lint/type**

Run: `pytest tests/test_intent.py -v && ruff check src/rag/chat/intent.py && mypy src/rag/chat/intent.py`
Expected: PASS, no lint/type errors

- [ ] **Step 5: Commit**

```bash
git add src/rag/chat/intent.py tests/test_intent.py
git commit -m "feat(chat): TurnRouter facade composing classifier + responder"
```

---

### Task 4: Branch `run_turn_stream` on intent

**Files:**
- Modify: `src/rag/chat/service.py`
- Test: `tests/test_chat_stream.py`

- [ ] **Step 1: Write the failing test**

Add a `_router` helper and two tests to `tests/test_chat_stream.py`. Add the import
`from rag.chat.intent import TurnRouter` and `from rag.retrieval.stream import StatusEvent`
to the existing imports.

```python
def _router(responses: list[str]) -> TurnRouter:
    return TurnRouter(ScriptedLLM(responses))


async def test_run_turn_stream_conversational_skips_retrieval() -> None:
    repo = _FakeRepo()

    class _NoRetrievalPipeline:
        async def answer_stream(self, *a: object, **k: object):
            raise AssertionError("retrieval must not run for a conversational turn")
            yield  # pragma: no cover - makes this an async generator

    events = [e async for e in run_turn_stream(
        repo, _condenser(), _NoRetrievalPipeline(), _router(["CONVERSATIONAL", "Hey there!"]),
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="Hoola amigos", trace_id=None,
    )]
    final = [e for e in events if isinstance(e, FinalEvent)][-1]
    assert final.answer.is_fallback is False
    assert final.answer.citations == []
    assert final.answer.confidence is None
    assert "".join(e.delta for e in events if isinstance(e, TokenEvent)) == "Hey there!"
    assert [m.role for m in repo.rows] == ["user", "assistant"]
    assert repo.rows[1].content == "Hey there!"


async def test_run_turn_stream_knowledge_still_retrieves() -> None:
    repo = _FakeRepo()
    answer_text = "The deployment failed due to a database timeout [C1]."
    pipeline = await _pipeline(ScriptedLLM([answer_text]))
    events = [e async for e in run_turn_stream(
        repo, _condenser(), pipeline, _router(["KNOWLEDGE"]),
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="why did the deployment fail?", trace_id=None,
    )]
    final = [e for e in events if isinstance(e, FinalEvent)][-1]
    assert final.answer.citations  # RAG path produced citations
```

Update the two **existing** stream tests to pass a knowledge router as the new 4th
positional argument: in both `test_run_turn_stream_persists_user_then_assistant` and
`test_run_turn_stream_resumes_trailing_user_without_duplicating`, change the call to
`run_turn_stream(repo, _condenser(), pipeline, _router(["KNOWLEDGE"]), conversation_id=...)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_chat_stream.py -v`
Expected: FAIL — `run_turn_stream()` got an unexpected positional / `TypeError` (router param not yet added)

- [ ] **Step 3: Modify `run_turn_stream`**

In `src/rag/chat/service.py` add imports at the top:

```python
from rag.chat.intent import Intent, TurnRouter
from rag.domain.models import Answer
from rag.retrieval.stream import FinalEvent, StatusEvent, StreamEvent, TokenEvent
```

(`Answer`, `FinalEvent` and `StreamEvent` are already imported — keep a single combined
import line for `rag.retrieval.stream`; add `StatusEvent` and `TokenEvent` to it.)

Change the signature to add `router` as the 4th positional parameter and branch on intent
immediately after `user_text` is resolved:

```python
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
    prior = await repo.messages(conversation_id)
    if prior and prior[-1].role == "user":
        history = [(m.role, m.content) for m in prior[:-1]]
        user_text = prior[-1].content
    else:
        history = [(m.role, m.content) for m in prior]
        await repo.add_message(conversation_id, role="user", content=text)
        user_text = text

    if await router.classify(history, user_text) is Intent.CONVERSATIONAL:
        yield StatusEvent("generating")
        parts: list[str] = []
        async for token in router.respond_stream(history, user_text):
            parts.append(token)
            yield TokenEvent(token)
        reply = "".join(parts)
        yield FinalEvent(
            Answer(query=user_text, text=reply, citations=[], confidence=None,
                   is_fallback=False, trace_id=trace_id)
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
```

Keep the existing docstring; add a sentence noting the conversational branch.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_chat_stream.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/rag/chat/service.py tests/test_chat_stream.py
git commit -m "feat(chat): route conversational turns in run_turn_stream"
```

---

### Task 5: Branch `run_turn` on intent (non-streaming)

**Files:**
- Modify: `src/rag/chat/service.py`
- Test: `tests/test_chat_service.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_chat_service.py`. Add `from rag.chat.intent import TurnRouter` and
`from tests.helpers import ScriptedLLM` to the imports.

```python
async def test_run_turn_conversational_returns_reply_without_pipeline():
    class _ExplodingPipeline:
        async def answer(self, *a, **k):
            raise AssertionError("pipeline must not run for a conversational turn")

    repo, condenser = _FakeRepo(), _FakeCondenser()
    router = TurnRouter(ScriptedLLM(["CONVERSATIONAL", "Hey there!"]))
    result = await run_turn(
        repo, condenser, _ExplodingPipeline(), router,
        conversation_id="c1", tenant_id="t1", access_roles=["eng"],
        text="hi there", trace_id="tr",
    )
    assert result.content == "Hey there!"
    assert result.citations == []
    assert result.confidence is None
    assert result.is_fallback is False
    assert [m["role"] for m in repo.added] == ["user", "assistant"]
    assert repo.added[1]["content"] == "Hey there!"
```

Update the existing `test_run_turn_condenses_persists_user_then_assistant` call to pass a
knowledge router: `run_turn(repo, condenser, pipeline, TurnRouter(ScriptedLLM(["KNOWLEDGE"])), conversation_id=...)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_chat_service.py -v`
Expected: FAIL — `run_turn()` got an unexpected positional argument / `TypeError`

- [ ] **Step 3: Modify `run_turn`**

Change the signature to add `router` as the 4th positional parameter and branch after the
user message is persisted:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_chat_service.py -v && ruff check src/rag/chat/service.py && mypy src/rag/chat/service.py`
Expected: PASS, no lint/type errors

- [ ] **Step 5: Commit**

```bash
git add src/rag/chat/service.py tests/test_chat_service.py
git commit -m "feat(chat): route conversational turns in run_turn"
```

---

### Task 6: Wire `TurnRouter` through DI and the conversation routes

**Files:**
- Modify: `src/rag/bootstrap.py`, `src/rag/api/app.py`, `src/rag/api/deps.py`, `src/rag/api/routes/conversations.py`
- Test: `tests/test_conversations_stream_api.py`

- [ ] **Step 1: Write the failing test**

In `tests/test_conversations_stream_api.py`:

1. Add imports:
```python
from rag.api.deps import get_turn_router
from rag.chat.intent import TurnRouter
from tests.helpers import ScriptedLLM
```

2. Change `_build_app` to accept an optional router factory (default classifies KNOWLEDGE so
the existing pipeline tests are unaffected), and register the override:
```python
def _build_app(turn_router=None) -> object:
    settings = Settings(
        env="development",
        log_level="WARNING",
        security=SecuritySettings(auth_required=True, token_secret=_TOKEN_SECRET),
    )
    app = create_app(settings, build_context=False)
    app.dependency_overrides[get_condenser] = lambda: _FakeCondenser()
    app.dependency_overrides[get_rag_pipeline] = lambda: _FakePipeline()
    app.dependency_overrides[get_turn_router] = turn_router or (
        lambda: TurnRouter(ScriptedLLM(["KNOWLEDGE"]))
    )
    install_fake_conversation_repo(app)
    return app
```

3. Thread the factory through `_async_client`:
```python
@asynccontextmanager
async def _async_client(turn_router=None) -> AsyncIterator[httpx.AsyncClient]:
    app = _build_app(turn_router)
    transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c
```

4. Add the greeting test:
```python
@pytest.mark.asyncio
async def test_stream_endpoint_greeting_returns_conversational_final() -> None:
    factory = lambda: TurnRouter(ScriptedLLM(["CONVERSATIONAL", "Hey there!"]))  # noqa: E731
    async with _async_client(factory) as client:
        created = await client.post(
            "/conversations", json={"first_message": "Hoola amigos"},
            headers=_auth_headers("alice"),
        )
        cid = created.json()["conversation_id"]
        async with client.stream(
            "POST", f"/conversations/{cid}/messages/stream",
            json={"text": "Hoola amigos"}, headers=_auth_headers("alice"),
        ) as resp:
            assert resp.status_code == 200
            body = ""
            async for chunk in resp.aiter_text():
                body += chunk
        assert "event: token" in body
        assert "event: final" in body
        assert "Hey there!" in body
        assert '"is_fallback": false' in body
        assert '"citations": []' in body
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_conversations_stream_api.py -v`
Expected: FAIL with `ImportError: cannot import name 'get_turn_router' from 'rag.api.deps'`

- [ ] **Step 3a: Add the dependency (`src/rag/api/deps.py`)**

Add the import and getter:

```python
from rag.chat.intent import TurnRouter
```

```python
def get_turn_router(request: Request) -> TurnRouter:
    router = getattr(request.app.state, "turn_router", None)
    if not isinstance(router, TurnRouter):  # pragma: no cover - startup failure
        raise HTTPException(status_code=503, detail="turn router unavailable")
    return router
```

- [ ] **Step 3b: Build it in bootstrap (`src/rag/bootstrap.py`)**

Add the import `from rag.chat.intent import TurnRouter`. Add a field to `AppContext`:

```python
    turn_router: TurnRouter
```

In `AppContext.create`, after `condenser = QuestionCondenser(embedder)`:

```python
        turn_router = TurnRouter(embedder)
```

And pass it in the `return cls(...)` call:

```python
            turn_router=turn_router,
```

- [ ] **Step 3c: Expose on app state (`src/rag/api/app.py`)**

After `app_.state.condenser = context.condenser`:

```python
            app_.state.turn_router = context.turn_router
```

- [ ] **Step 3d: Inject into the routes (`src/rag/api/routes/conversations.py`)**

Update imports:

```python
from rag.api.deps import get_condenser, get_rag_pipeline, get_session, get_turn_router
from rag.chat.intent import TurnRouter
```

In `post_message`, add the dependency and pass it positionally to `run_turn`:

```python
    router: TurnRouter = Depends(get_turn_router),
```
```python
    result: TurnResult = await run_turn(
        repo, condenser, pipeline, router,
        conversation_id=conversation_id,
        # ...remaining keyword args unchanged (tenant_id, access_roles, text, trace_id)
    )
```

In `stream_message`, add the same dependency and pass it to `run_turn_stream`:

```python
    router: TurnRouter = Depends(get_turn_router),
```
```python
            async for ev in run_turn_stream(
                repo, condenser, pipeline, router,
                conversation_id=conversation_id,
                # ...remaining keyword args unchanged (tenant_id, access_roles, text, trace_id)
            ):
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_conversations_stream_api.py tests/test_conversations_api.py -v`
Expected: PASS (greeting test + existing stream/create/cross-user tests)

- [ ] **Step 5: Full verification**

Run: `ruff check src tests && mypy src && pytest -q`
Expected: all green (137 prior + new intent/router tests pass; docker-integration tests skip)

- [ ] **Step 6: Commit**

```bash
git add src/rag/bootstrap.py src/rag/api/app.py src/rag/api/deps.py \
        src/rag/api/routes/conversations.py tests/test_conversations_stream_api.py
git commit -m "feat(api): wire TurnRouter into conversation turns"
```

---

## Verification

- `ruff check src tests`, `mypy src`, `pytest -q` all green.
- Manual: in the chat console, sending "Hoola amigos" streams a friendly greeting (no "Insufficient evidence", no citations); sending a real corpus question still streams a grounded, cited answer.
- `/query` behaviour is unchanged (no router in that path).

## Notes for the implementer

- The classifier defaults to `KNOWLEDGE` on **any** ambiguity or error — never weaken this; it's the guardrail that keeps real questions grounded.
- The conversational reply intentionally has `citations=[]`, `confidence=None`, `is_fallback=False` so the existing frontend renders it as a normal assistant message (no frontend change).
- The router adds one cheap LLM call per chat turn; keep `max_tokens` small for the classifier (single-word output).
