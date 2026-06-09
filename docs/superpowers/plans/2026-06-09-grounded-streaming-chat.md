# Grounded Streaming Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the chat console stream answers live (ChatGPT/Claude-style), remove the new-chat teleport pause, and replace the hard "Insufficient evidence" decline with soft grounding (keep the answer + a caveat line) — while preserving the hard decline only for no-evidence / below-threshold turns.

**Architecture:** Two repos. Backend (FastAPI) gains a streaming path that runs the existing retrieve→rerank→confidence gate, then **streams the live LLM generation tokens** over SSE and validates citations at the end — appending a caveat line instead of discarding weak answers. A new SSE endpoint drives it. The BFF (Next.js) proxies the SSE stream to the browser with the bearer cookie; a client hook renders tokens progressively and auto-starts the first turn so new chats stream in place.

**Tech Stack:** Python 3.12, FastAPI, httpx (streaming), pytest. Next.js 16 (route handlers, server components), React 19, vitest.

**Two working directories:**
- **BACKEND** = `/Users/thakurcoder/development/personal/python/enterprise_grade_retrieval_augmented_generation` (branch `feat/streaming-chat`)
- **FRONTEND** = `/Users/thakurcoder/development/personal/poc/enterprise_grade_retrieval_augmented_generation_ui` (branch `feat/streaming-chat`)

Each task states which repo it runs in. Run all backend commands from the BACKEND dir, all frontend commands from the FRONTEND dir.

**Refinement vs. spec:** the caveat is carried *inside* `final.text` (appended as a trailing line prefixed `⚠️`), not as a separate SSE event — the caveat is only known after generation completes, so a separate event gives no timing benefit, and embedding it keeps the live render and the post-refresh canonical render identical. SSE events are therefore: `status`, `token`, `final`, `error`.

---

## SSE event contract (reference)

One JSON object per SSE frame (`event: <name>\ndata: <json>\n\n`):

| event | data | when |
|---|---|---|
| `status` | `{"phase": "retrieving"\|"reranking"\|"generating"}` | as each phase starts |
| `token` | `{"delta": "<text>"}` | each live LLM chunk (grounded path only) |
| `final` | `{"text", "citations": [...], "confidence": {...}\|null, "is_fallback": bool}` | once, at the end |
| `error` | `{"message": "<text>"}` | on failure |

Hard-decline turns (no evidence / below threshold) emit `status` then `final` with `is_fallback:true` and **no** `token` events.

---

## BACKEND

### Task 1: `complete_stream` on the LLM provider

**Files:**
- Modify: `src/rag/providers/base.py` (add abstract method to `LLMProvider`)
- Modify: `tests/helpers.py` (`ScriptedLLM.complete_stream`)
- Modify: `src/rag/providers/openrouter.py` (`OpenRouterClient.complete_stream`)
- Test: `tests/test_openrouter_stream.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_openrouter_stream.py`:

```python
"""Streaming completion: scripted double + OpenRouter SSE parsing."""

from __future__ import annotations

import httpx

from rag.config import OpenRouterSettings
from rag.providers.openrouter import OpenRouterClient
from tests.helpers import ScriptedLLM


async def test_scripted_complete_stream_reconstructs_response() -> None:
    llm = ScriptedLLM(["Hello there friend"])
    chunks = [c async for c in llm.complete_stream(system="s", user="u")]
    assert "".join(chunks) == "Hello there friend"
    assert len(chunks) > 1  # actually streamed in pieces
    assert llm.calls == [("s", "u")]


async def test_openrouter_complete_stream_parses_sse_deltas() -> None:
    body = (
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b'data: {"choices":[{"delta":{}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        import json
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    # Construct OpenRouterSettings with whatever fields it actually requires — open
    # src/rag/config.py and pass the required ones (api_key, generation_model,
    # embedding_model, embedding_dim, and any others without defaults).
    settings = OpenRouterSettings(api_key="k", generation_model="m", embedding_model="e", embedding_dim=8)
    client = httpx.AsyncClient(base_url="http://test", transport=transport)
    provider = OpenRouterClient(settings, client=client)
    out = [c async for c in provider.complete_stream(system="s", user="u")]
    assert "".join(out) == "Hello"
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_openrouter_stream.py -v`
Expected: FAIL — `AttributeError: 'ScriptedLLM' object has no attribute 'complete_stream'`.

- [ ] **Step 3: Add the abstract method to `LLMProvider`**

In `src/rag/providers/base.py`, update the imports and the `LLMProvider` class:

```python
from collections.abc import AsyncIterator, Mapping, Sequence
```

```python
class LLMProvider(ABC):
    """Chat-completion generation (used by the constrained generator in Phase 3)."""

    @abstractmethod
    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Return the assistant message text for the given system+user prompt."""

    @abstractmethod
    def complete_stream(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield assistant message text deltas as they are generated."""
```

> Note: `complete_stream` is declared as a regular method returning `AsyncIterator[str]` (not `async def`) so implementations can be `async def ... yield` generators while the ABC stays abstract.

- [ ] **Step 4: Implement `ScriptedLLM.complete_stream`**

In `tests/helpers.py`, add to `ScriptedLLM` (keep the existing `complete`):

```python
    async def complete_stream(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> "AsyncIterator[str]":
        self.calls.append((system, user))
        text = self._responses.pop(0) if self._responses else ""
        words = text.split(" ")
        for i, word in enumerate(words):
            # Re-attach the space we split on (except after the last word) so the stream
            # reconstructs the original text exactly.
            yield word if i == len(words) - 1 else f"{word} "
```

Add the import at the top of `tests/helpers.py`:

```python
from collections.abc import AsyncIterator, Sequence
```

- [ ] **Step 5: Implement `OpenRouterClient.complete_stream`**

In `src/rag/providers/openrouter.py` add `import json` near the top imports, update the typing import to include `AsyncIterator`:

```python
from collections.abc import AsyncIterator, Sequence
```

Then add this method right after `complete`:

```python
    async def complete_stream(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, object] = {
            "model": self._settings.generation_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # No mid-stream retry: a partial stream can't be safely resumed. We connect once
        # and surface failures to the caller, which decides how to recover.
        async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = obj["choices"][0]["delta"].get("content")
                if delta:
                    yield delta
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `python -m pytest tests/test_openrouter_stream.py -v`
Expected: PASS (both tests).

- [ ] **Step 7: Lint + type check**

Run: `ruff check src tests && mypy src`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
git add src/rag/providers/base.py src/rag/providers/openrouter.py tests/helpers.py tests/test_openrouter_stream.py
git commit -m "feat(providers): streaming completion (complete_stream)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: `generate_stream` on the constrained generator

**Files:**
- Modify: `src/rag/generation/generator.py`
- Test: `tests/test_generator_stream.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_generator_stream.py`:

```python
"""Streaming generation: token deltas then a terminal validation result."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.embedding.service import IndexingService
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.generation.generator import ConstrainedGenerator, GenerationDone, TokenDelta
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.config import RetrievalSettings
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from tests.helpers import ScriptedLLM


def _doc(text: str) -> Document:
    return Document(text=text, content_hash=compute_content_hash(text),
                    metadata=DocumentMetadata(source=SourceType.PLAINTEXT))


async def _chunks():
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    retrieved = await retriever.retrieve("why did the deployment fail?", tenant_id="default", top_k=10)
    return await IdentityReranker().rerank("why did the deployment fail?", retrieved, top_n=5)


async def test_generate_stream_yields_tokens_then_valid_done() -> None:
    chunks = await _chunks()
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    gen = ConstrainedGenerator(llm)
    events = [e async for e in gen.generate_stream("why did the deployment fail?", chunks)]
    tokens = [e for e in events if isinstance(e, TokenDelta)]
    done = [e for e in events if isinstance(e, GenerationDone)]
    assert tokens and "".join(t.delta for t in tokens).strip().endswith("[C1].")
    assert len(done) == 1
    assert done[0].validation.is_valid
    assert done[0].needs_caveat is False


async def test_generate_stream_flags_caveat_on_uncited_claim() -> None:
    chunks = await _chunks()
    llm = ScriptedLLM([
        "The deployment failed due to a database timeout [C1]. "
        "There were also seventeen unrelated cascading network errors that morning."
    ])
    gen = ConstrainedGenerator(llm)
    events = [e async for e in gen.generate_stream("why did the deployment fail?", chunks)]
    done = [e for e in events if isinstance(e, GenerationDone)][0]
    assert done.needs_caveat is True
    assert done.validation.citations  # the valid [C1] is still surfaced
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_generator_stream.py -v`
Expected: FAIL — `ImportError: cannot import name 'GenerationDone'`.

- [ ] **Step 3: Add the streaming events + method**

In `src/rag/generation/generator.py`, add `AsyncIterator` to the imports:

```python
from collections.abc import AsyncIterator, Sequence
```

Add these dataclasses after the existing `GenerationOutput`:

```python
@dataclass(slots=True)
class TokenDelta:
    """A streamed fragment of the generation."""

    delta: str


@dataclass(slots=True)
class GenerationDone:
    """Terminal event of a streamed generation: full text + its citation validation."""

    text: str
    validation: CitationValidation
    is_insufficient: bool

    @property
    def needs_caveat(self) -> bool:
        """Grounded answer that failed citation validation — keep it, but flag it."""
        return not self.is_insufficient and not self.validation.is_valid


GenerationEvent = TokenDelta | GenerationDone
```

Add the streaming method to `ConstrainedGenerator` (after `generate`):

```python
    async def generate_stream(
        self, query: str, chunks: Sequence[RetrievedChunk]
    ) -> AsyncIterator[GenerationEvent]:
        """Stream the live generation, then emit a terminal validation result.

        Unlike :meth:`generate`, there is no corrective retry — a streamed answer can't be
        invisibly regenerated. Weak citations are surfaced via ``GenerationDone.needs_caveat``
        and the pipeline appends a caveat instead of discarding the answer.
        """
        user = build_user_prompt(query, chunks)
        parts: list[str] = []
        async for delta in self._llm.complete_stream(
            system=SYSTEM_PROMPT, user=user, max_tokens=self._max_tokens
        ):
            parts.append(delta)
            yield TokenDelta(delta=delta)
        text = "".join(parts).strip()
        yield GenerationDone(
            text=text,
            validation=validate(text, chunks),
            is_insufficient=text == INSUFFICIENT_EVIDENCE,
        )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_generator_stream.py -v`
Expected: PASS.

- [ ] **Step 5: Lint + type check**

Run: `ruff check src tests && mypy src`
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add src/rag/generation/generator.py tests/test_generator_stream.py
git commit -m "feat(generation): generate_stream with end-of-stream citation validation

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: `answer_stream` on the pipeline (soft grounding)

**Files:**
- Create: `src/rag/retrieval/stream.py` (stream event types)
- Modify: `src/rag/generation/fallback.py` (add `GROUNDING_CAVEAT`)
- Modify: `src/rag/retrieval/pipeline.py` (`answer_stream`)
- Test: `tests/test_pipeline_stream.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_pipeline_stream.py`:

```python
"""Streaming pipeline: phases, soft-grounding caveat, hard declines."""

from __future__ import annotations

from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Answer, Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.fallback import GROUNDING_CAVEAT
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from rag.retrieval.stream import FinalEvent, StatusEvent, TokenEvent
from tests.helpers import ScriptedLLM


def _doc(text: str) -> Document:
    return Document(text=text, content_hash=compute_content_hash(text),
                    metadata=DocumentMetadata(source=SourceType.PLAINTEXT))


async def _pipeline(store: InMemoryVectorStore, llm: ScriptedLLM, *, threshold: float = 0.0) -> RagPipeline:
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=threshold)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)


async def _indexed() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))
    return store


async def test_answer_stream_grounded_streams_tokens_then_final() -> None:
    store = await _indexed()
    llm = ScriptedLLM(["The deployment failed due to a database timeout [C1]."])
    pipeline = await _pipeline(store, llm)
    events = [e async for e in pipeline.answer_stream("why did the deployment fail?", trace_id="t-1")]

    phases = [e.phase for e in events if isinstance(e, StatusEvent)]
    assert phases == ["retrieving", "reranking", "generating"]
    assert any(isinstance(e, TokenEvent) for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert isinstance(final, Answer)
    assert final.is_fallback is False
    assert final.citations
    assert GROUNDING_CAVEAT not in final.text


async def test_answer_stream_appends_caveat_on_weak_grounding() -> None:
    store = await _indexed()
    llm = ScriptedLLM([
        "The deployment failed due to a database timeout [C1]. "
        "There were also seventeen unrelated cascading network errors that morning."
    ])
    pipeline = await _pipeline(store, llm)
    events = [e async for e in pipeline.answer_stream("why did the deployment fail?")]
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert final.is_fallback is False
    assert final.citations
    assert final.text.endswith(GROUNDING_CAVEAT)


async def test_answer_stream_no_results_hard_declines_without_tokens() -> None:
    store = InMemoryVectorStore()  # empty
    llm = ScriptedLLM(["should not be called"])
    pipeline = await _pipeline(store, llm)
    events = [e async for e in pipeline.answer_stream("anything?")]
    assert not any(isinstance(e, TokenEvent) for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert final.is_fallback is True
    assert final.text == INSUFFICIENT_EVIDENCE
    assert llm.calls == []


async def test_answer_stream_below_threshold_hard_declines_without_tokens() -> None:
    store = await _indexed()
    llm = ScriptedLLM(["unused"])
    pipeline = await _pipeline(store, llm, threshold=1.1)  # impossible to meet
    events = [e async for e in pipeline.answer_stream("why did the deployment fail?")]
    assert not any(isinstance(e, TokenEvent) for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1].answer
    assert final.is_fallback is True
    assert llm.calls == []
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_pipeline_stream.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rag.retrieval.stream'`.

- [ ] **Step 3: Create the stream event types**

Create `src/rag/retrieval/stream.py`:

```python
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
```

- [ ] **Step 4: Add the caveat constant**

In `src/rag/generation/fallback.py`, add after the imports:

```python
# Appended to a grounded answer whose citations didn't fully validate. The answer is kept
# (the sources are shown alongside) but flagged so the reader verifies it — the soft-grounding
# counterpart to the hard "insufficient evidence" decline.
GROUNDING_CAVEAT = (
    "⚠️ Parts of this answer may not be fully supported by your sources — "
    "please verify against the citations below."
)
```

- [ ] **Step 5: Add `answer_stream` to the pipeline**

In `src/rag/retrieval/pipeline.py`, update imports:

```python
from collections.abc import AsyncIterator, Sequence
```

```python
from rag.generation.fallback import GROUNDING_CAVEAT, low_confidence_answer, no_results_answer
from rag.generation.generator import ConstrainedGenerator, GenerationDone, TokenDelta
from rag.retrieval.stream import FinalEvent, StatusEvent, StreamEvent, TokenEvent
```

Add this method to `RagPipeline` (after `_answer_uncached`):

```python
    async def answer_stream(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        access_roles: Sequence[str] | None = None,
        trace_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Streamed answer: retrieve → rerank → confidence gate → live generation.

        Hard-declines (no evidence / below threshold) emit a fallback ``FinalEvent`` with no
        token events. Otherwise the live generation streams as ``TokenEvent``s; a grounded
        answer that fails citation validation keeps its text with :data:`GROUNDING_CAVEAT`
        appended rather than being discarded. Streamed turns are not cached.
        """
        yield StatusEvent("retrieving")
        retrieved = await self._retriever.retrieve(
            query, tenant_id=tenant_id, top_k=self._settings.top_k, access_roles=access_roles
        )
        if not retrieved:
            _logger.info("no_results", tenant_id=tenant_id)
            yield FinalEvent(no_results_answer(query, trace_id=trace_id))
            return

        yield StatusEvent("reranking")
        reranked = await self._reranker.rerank(
            query, retrieved, top_n=self._settings.rerank_top_n
        )
        confidence = self._confidence.score(reranked)
        if confidence.value < self._settings.confidence_threshold:
            _logger.info(
                "low_confidence_fallback",
                tenant_id=tenant_id,
                confidence=round(confidence.value, 3),
                threshold=self._settings.confidence_threshold,
            )
            yield FinalEvent(low_confidence_answer(query, confidence, trace_id=trace_id))
            return

        yield StatusEvent("generating")
        done: GenerationDone | None = None
        async for ev in self._generator.generate_stream(query, reranked):
            if isinstance(ev, TokenDelta):
                yield TokenEvent(ev.delta)
            else:
                done = ev
        assert done is not None  # generate_stream always ends with GenerationDone

        if done.is_insufficient:
            # The model itself declined — treat as a hard decline (no citations leaked).
            _logger.info("insufficient_generation", tenant_id=tenant_id)
            yield FinalEvent(low_confidence_answer(query, confidence, trace_id=trace_id))
            return

        text = done.text
        if done.needs_caveat:
            _logger.info(
                "grounding_caveat",
                tenant_id=tenant_id,
                invalid_tags=done.validation.invalid_tags,
                uncited=len(done.validation.uncited_sentences),
            )
            text = f"{text}\n\n{GROUNDING_CAVEAT}"

        _logger.info(
            "answered_stream",
            tenant_id=tenant_id,
            confidence=round(confidence.value, 3),
            citations=len(done.validation.citations),
            caveat=done.needs_caveat,
        )
        yield FinalEvent(
            Answer(
                query=query,
                text=text,
                citations=done.validation.citations,
                confidence=confidence,
                is_fallback=False,
                trace_id=trace_id,
            )
        )
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `python -m pytest tests/test_pipeline_stream.py -v`
Expected: PASS (all four).

- [ ] **Step 7: Lint + type check**

Run: `ruff check src tests && mypy src`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
git add src/rag/retrieval/stream.py src/rag/retrieval/pipeline.py src/rag/generation/fallback.py tests/test_pipeline_stream.py
git commit -m "feat(retrieval): streaming answer_stream with soft-grounding caveat

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: `run_turn_stream` turn orchestration

**Files:**
- Modify: `src/rag/chat/service.py`
- Test: `tests/test_chat_stream.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_chat_stream.py`. It uses a tiny fake repo (mirrors the `_Repo` protocol):

```python
"""run_turn_stream: relays events, persists user+assistant, resumes trailing-user turns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.chat.service import run_turn_stream
from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.condense import QuestionCondenser
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from rag.retrieval.stream import FinalEvent, TokenEvent
from tests.helpers import ScriptedLLM


@dataclass
class _Msg:
    role: str
    content: str


@dataclass
class _FakeRepo:
    rows: list[_Msg] = field(default_factory=list)

    async def messages(self, conversation_id: str) -> list[_Msg]:
        return list(self.rows)

    async def add_message(self, conversation_id: str, *, role: str, content: str,
                          citations: Any = None, confidence: Any = None,
                          is_fallback: bool = False) -> _Msg:
        m = _Msg(role=role, content=content)
        self.rows.append(m)
        return m


def _doc(text: str) -> Document:
    return Document(text=text, content_hash=compute_content_hash(text),
                    metadata=DocumentMetadata(source=SourceType.PLAINTEXT))


async def _pipeline(llm: ScriptedLLM) -> RagPipeline:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)


# QuestionCondenser with a no-history shortcut needs an LLM only for follow-ups; pass a
# scripted one that echoes the standalone question if it's ever called.
def _condenser() -> QuestionCondenser:
    return QuestionCondenser(ScriptedLLM(["why did the deployment fail?"]))


async def test_run_turn_stream_persists_user_then_assistant() -> None:
    repo = _FakeRepo()
    pipeline = await _pipeline(ScriptedLLM(["The deployment failed due to a database timeout [C1]."]))
    events = [e async for e in run_turn_stream(
        repo, _condenser(), pipeline,
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="why did the deployment fail?", trace_id=None,
    )]
    assert any(isinstance(e, TokenEvent) for e in events)
    assert [m.role for m in repo.rows] == ["user", "assistant"]
    assert repo.rows[0].content == "why did the deployment fail?"
    assert "[C1]" in repo.rows[1].content


async def test_run_turn_stream_resumes_trailing_user_without_duplicating() -> None:
    # Simulates the new-chat flow: the user message is already persisted by create.
    repo = _FakeRepo(rows=[_Msg(role="user", content="why did the deployment fail?")])
    pipeline = await _pipeline(ScriptedLLM(["The deployment failed due to a database timeout [C1]."]))
    events = [e async for e in run_turn_stream(
        repo, _condenser(), pipeline,
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="why did the deployment fail?", trace_id=None,
    )]
    final = [e for e in events if isinstance(e, FinalEvent)][-1]
    assert final.answer.citations
    # Exactly one user row (not duplicated) + the new assistant row.
    assert [m.role for m in repo.rows] == ["user", "assistant"]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_chat_stream.py -v`
Expected: FAIL — `ImportError: cannot import name 'run_turn_stream'`.

- [ ] **Step 3: Implement `run_turn_stream`**

In `src/rag/chat/service.py`, update imports:

```python
from collections.abc import AsyncIterator, Sequence
```

```python
from rag.domain.models import Answer
from rag.retrieval.stream import FinalEvent, StreamEvent
```

Add after `run_turn`:

```python
async def run_turn_stream(
    repo: _Repo,
    condenser: QuestionCondenser,
    pipeline: RagPipeline,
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
    """
    prior = await repo.messages(conversation_id)
    if prior and prior[-1].role == "user":
        history = [(m.role, m.content) for m in prior[:-1]]
        user_text = prior[-1].content
    else:
        history = [(m.role, m.content) for m in prior]
        await repo.add_message(conversation_id, role="user", content=text)
        user_text = text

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

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_chat_stream.py -v`
Expected: PASS (both).

- [ ] **Step 5: Lint + type check**

Run: `ruff check src tests && mypy src`
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add src/rag/chat/service.py tests/test_chat_stream.py
git commit -m "feat(chat): run_turn_stream with trailing-user resume

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: SSE endpoint + create persists user message only

**Files:**
- Modify: `src/rag/api/routes/conversations.py`
- Test: `tests/test_conversations_stream_api.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_conversations_stream_api.py`. Follow the existing `tests/test_conversations_api.py` for app/client/auth setup — open that file first and reuse its fixtures/helpers (app factory, DI overrides, dev-token/principal helper). The new tests:

```python
"""Streaming endpoint + create-persists-user-only behavior."""

from __future__ import annotations

# Reuse the harness from the existing conversations API test. Import its app/client/auth
# helpers (e.g. `make_client`, `auth_headers`) — match the actual names in that file.
from tests.test_conversations_api import make_client, auth_headers  # adjust to real names


async def test_create_persists_user_message_only_no_assistant() -> None:
    async with make_client() as client:
        r = await client.post("/conversations", json={"first_message": "why did the deployment fail?"},
                              headers=auth_headers("alice"))
        assert r.status_code == 200
        msgs = r.json()["messages"]
        assert [m["role"] for m in msgs] == ["user"]
        assert msgs[0]["content"] == "why did the deployment fail?"


async def test_stream_endpoint_returns_event_stream_with_final() -> None:
    async with make_client() as client:
        created = await client.post("/conversations", json={"first_message": "why did the deployment fail?"},
                                    headers=auth_headers("alice"))
        cid = created.json()["conversation_id"]
        async with client.stream("POST", f"/conversations/{cid}/messages/stream",
                                 json={"text": "why did the deployment fail?"},
                                 headers=auth_headers("alice")) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = ""
            async for chunk in resp.aiter_text():
                body += chunk
        assert "event: status" in body
        assert "event: final" in body


async def test_stream_endpoint_cross_user_404() -> None:
    async with make_client() as client:
        created = await client.post("/conversations", json={"first_message": "hi"},
                                    headers=auth_headers("alice"))
        cid = created.json()["conversation_id"]
        async with client.stream("POST", f"/conversations/{cid}/messages/stream",
                                 json={"text": "hi"}, headers=auth_headers("bob")) as resp:
            assert resp.status_code == 404
```

> If the existing test file's helpers have different names, adapt these three tests to call them. The behaviors asserted (create→user-only, stream→event-stream with status+final, cross-user→404) are what matter.

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_conversations_stream_api.py -v`
Expected: FAIL — create still returns a `["user","assistant"]` message list, and the stream route 404s (not yet defined).

- [ ] **Step 3: Change `create_conversation` to persist the user message only**

In `src/rag/api/routes/conversations.py`, replace the `run_turn(...)` block inside `create_conversation` (currently lines ~108-116) with a plain user-message insert:

```python
    if body.first_message:
        await repo.add_message(
            conv.conversation_id, role="user", content=body.first_message
        )
```

(The `condenser` and `pipeline` dependencies are no longer used by create — remove them from `create_conversation`'s signature if they're now unused, but keep them imported for the stream/post endpoints.)

- [ ] **Step 4: Add the streaming endpoint + SSE serialization**

Add imports at the top of `src/rag/api/routes/conversations.py`:

```python
import json
from fastapi.responses import StreamingResponse
from rag.chat.service import run_turn, run_turn_stream, title_for, TurnResult
from rag.retrieval.stream import FinalEvent, StatusEvent, StreamEvent, TokenEvent
```

(Merge with the existing `from rag.chat.service import ...` line rather than duplicating it.)

Add the SSE helpers near the module's other helpers:

```python
def _sse(event: StreamEvent) -> str:
    if isinstance(event, StatusEvent):
        return _frame("status", {"phase": event.phase})
    if isinstance(event, TokenEvent):
        return _frame("token", {"delta": event.delta})
    a = event.answer  # FinalEvent
    return _frame(
        "final",
        {
            "text": a.text,
            "citations": [c.model_dump() for c in a.citations],
            "confidence": a.confidence.model_dump() if a.confidence else None,
            "is_fallback": a.is_fallback,
        },
    )


def _frame(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
```

Add the endpoint (after `post_message`):

```python
@router.post("/{conversation_id}/messages/stream")
async def stream_message(
    conversation_id: str,
    body: MessageRequest,
    request: Request,
    repo: ConversationRepository = Depends(get_conversation_repo),
    condenser: QuestionCondenser = Depends(get_condenser),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession | None = Depends(get_session),
) -> StreamingResponse:
    # Ownership is enforced before streaming starts, so a non-owner gets a clean 404.
    await _owned_or_404(repo, conversation_id, principal)
    trace_id = getattr(request.state, "trace_id", None)

    async def body_stream() -> "AsyncIterator[str]":
        try:
            async for ev in run_turn_stream(
                repo, condenser, pipeline,
                conversation_id=conversation_id,
                tenant_id=principal.tenant_id,
                access_roles=principal.access_roles,
                text=body.text,
                trace_id=trace_id,
            ):
                yield _sse(ev)
            if session is not None:
                await session.commit()
        except Exception:  # noqa: BLE001 - stream the failure to the client, don't 500 mid-body
            _logger.exception("stream_turn_failed", conversation_id=conversation_id)
            yield _frame("error", {"message": "The response could not be completed."})

    return StreamingResponse(
        body_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

Add `from collections.abc import AsyncIterator` to the imports if not present, and ensure `_logger` exists in this module (the other routes use one; reuse it — if absent, add `from rag.observability.logging import get_logger` and `_logger = get_logger("api.conversations")`).

- [ ] **Step 5: Run the tests to verify they pass**

Run: `python -m pytest tests/test_conversations_stream_api.py -v`
Expected: PASS (all three).

- [ ] **Step 6: Run the full conversations + pipeline suites (regression)**

Run: `python -m pytest tests/test_conversations_api.py tests/test_rag_pipeline.py tests/test_chat_service.py -v`
Expected: PASS. (The `create` change means any existing test asserting create runs a full turn must be updated — if one fails, update it to expect a single user message, since create no longer generates.)

- [ ] **Step 7: Lint + type check**

Run: `ruff check src tests && mypy src`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
git add src/rag/api/routes/conversations.py tests/test_conversations_stream_api.py tests/test_conversations_api.py
git commit -m "feat(api): SSE streaming endpoint; create persists user message only

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

- [ ] **Step 9: Full backend suite**

Run: `python -m pytest`
Expected: all green. Fix any test that assumed create generates a reply.

---

## FRONTEND

### Task 6: BFF SSE proxy route

**Files:**
- Create: `app/api/conversations/[id]/stream/route.ts`

- [ ] **Step 1: Create the proxy route**

Create `app/api/conversations/[id]/stream/route.ts`:

```ts
import { env } from "@/lib/env";
import { getToken } from "@/lib/session";

// SSE proxy: the browser streams from Next; Next streams from FastAPI with the bearer
// cookie attached server-to-server. We pipe the upstream body straight through unbuffered.
export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(
  req: Request,
  { params }: { params: Promise<{ id: string }> },
): Promise<Response> {
  const { id } = await params;
  const token = await getToken();
  if (!token) return new Response("Unauthorized", { status: 401 });

  const body = await req.text();
  const upstream = await fetch(`${env.apiBaseUrl}/conversations/${id}/messages/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body,
    cache: "no-store",
  });

  if (!upstream.ok || !upstream.body) {
    return new Response("Upstream error", { status: upstream.status || 502 });
  }

  return new Response(upstream.body, {
    headers: {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
    },
  });
}
```

- [ ] **Step 2: Type check**

Run: `npx tsc --noEmit`
Expected: clean.

- [ ] **Step 3: Commit**

```bash
git add "app/api/conversations/[id]/stream/route.ts"
git commit -m "feat(bff): SSE proxy route for streaming chat turns

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: SSE parsing + reducer (pure, tested)

**Files:**
- Create: `lib/sse.ts`
- Test: `lib/sse.test.ts` (create)

- [ ] **Step 1: Write the failing test**

Create `lib/sse.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { initialStreamState, parseFrames, reduceStream } from "./sse";

describe("parseFrames", () => {
  it("splits complete frames and returns the trailing partial as remainder", () => {
    const { events, rest } = parseFrames(
      'event: status\ndata: {"phase":"retrieving"}\n\nevent: token\ndata: {"delta":"Hi"}\n\nevent: tok',
    );
    expect(events).toEqual([
      { event: "status", payload: { phase: "retrieving" } },
      { event: "token", payload: { delta: "Hi" } },
    ]);
    expect(rest).toBe("event: tok");
  });
});

describe("reduceStream", () => {
  it("accumulates tokens then commits the final answer", () => {
    let s = initialStreamState();
    s = reduceStream(s, { event: "status", payload: { phase: "generating" } });
    s = reduceStream(s, { event: "token", payload: { delta: "Hel" } });
    s = reduceStream(s, { event: "token", payload: { delta: "lo" } });
    expect(s.phase).toBe("generating");
    expect(s.draftText).toBe("Hello");
    s = reduceStream(s, {
      event: "final",
      payload: { text: "Hello", citations: [{ label: "Doc-1" }], confidence: null, is_fallback: false },
    });
    expect(s.draftText).toBe("Hello");
    expect(s.citations).toHaveLength(1);
    expect(s.isFallback).toBe(false);
  });

  it("captures an error event", () => {
    const s = reduceStream(initialStreamState(), { event: "error", payload: { message: "boom" } });
    expect(s.phase).toBe("error");
    expect(s.error).toBe("boom");
  });
});
```

- [ ] **Step 2: Run it to verify it fails**

Run: `npx vitest run lib/sse.test.ts`
Expected: FAIL — cannot resolve `./sse`.

- [ ] **Step 3: Implement `lib/sse.ts`**

```ts
import type { Citation, ConfidenceScore } from "./types";

export type StreamPhase =
  | "idle"
  | "retrieving"
  | "reranking"
  | "generating"
  | "done"
  | "error";

export interface StreamState {
  phase: StreamPhase;
  draftText: string;
  citations: Citation[];
  confidence: ConfidenceScore | null;
  isFallback: boolean;
  error: string | null;
}

export interface SseEvent {
  event: string;
  payload: Record<string, unknown>;
}

export function initialStreamState(): StreamState {
  return { phase: "idle", draftText: "", citations: [], confidence: null, isFallback: false, error: null };
}

// Split a buffer into complete SSE frames (separated by a blank line); return the
// trailing partial frame as `rest` for the next read.
export function parseFrames(buffer: string): { events: SseEvent[]; rest: string } {
  const parts = buffer.split("\n\n");
  const rest = parts.pop() ?? "";
  const events: SseEvent[] = [];
  for (const part of parts) {
    let event = "message";
    let data = "";
    for (const line of part.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (!data) continue;
    try {
      events.push({ event, payload: JSON.parse(data) as Record<string, unknown> });
    } catch {
      // ignore malformed frame
    }
  }
  return { events, rest };
}

export function reduceStream(state: StreamState, ev: SseEvent): StreamState {
  switch (ev.event) {
    case "status":
      return { ...state, phase: (ev.payload.phase as StreamPhase) ?? state.phase };
    case "token":
      return { ...state, draftText: state.draftText + String(ev.payload.delta ?? "") };
    case "final":
      return {
        ...state,
        draftText: String(ev.payload.text ?? state.draftText),
        citations: (ev.payload.citations as Citation[]) ?? [],
        confidence: (ev.payload.confidence as ConfidenceScore | null) ?? null,
        isFallback: Boolean(ev.payload.is_fallback),
      };
    case "error":
      return { ...state, phase: "error", error: String(ev.payload.message ?? "Stream error") };
    default:
      return state;
  }
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `npx vitest run lib/sse.test.ts`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add lib/sse.ts lib/sse.test.ts
git commit -m "feat(bff): SSE frame parser + stream reducer

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: `useStreamingTurn` hook

**Files:**
- Create: `hooks/use-streaming-turn.ts`

- [ ] **Step 1: Implement the hook**

(No unit test — it's a thin wrapper over `fetch` + the tested reducer; it's exercised manually in verification. Keep all logic that *can* be pure in `lib/sse.ts`.)

```ts
"use client";

import { useCallback, useRef, useState } from "react";
import { initialStreamState, parseFrames, reduceStream, type StreamState } from "@/lib/sse";

export interface StreamingTurn extends StreamState {
  streaming: boolean;
  start: (text: string) => Promise<void>;
  reset: () => void;
}

export function useStreamingTurn(conversationId: string, onDone: () => void): StreamingTurn {
  const [state, setState] = useState<StreamState>(initialStreamState);
  const active = useRef(false);

  const start = useCallback(
    async (text: string) => {
      if (active.current) return;
      active.current = true;
      setState({ ...initialStreamState(), phase: "retrieving" });
      try {
        const res = await fetch(`/api/conversations/${conversationId}/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        if (!res.ok || !res.body) throw new Error("stream failed");
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const { events, rest } = parseFrames(buffer);
          buffer = rest;
          for (const ev of events) setState((s) => reduceStream(s, ev));
        }
        setState((s) => (s.phase === "error" ? s : { ...s, phase: "done" }));
        onDone();
      } catch {
        setState((s) => ({ ...s, phase: "error", error: "Couldn't complete the response." }));
      } finally {
        active.current = false;
      }
    },
    [conversationId, onDone],
  );

  const reset = useCallback(() => setState(initialStreamState()), []);

  const streaming = ["retrieving", "reranking", "generating"].includes(state.phase);
  return { ...state, streaming, start, reset };
}
```

- [ ] **Step 2: Type check**

Run: `npx tsc --noEmit`
Expected: clean.

- [ ] **Step 3: Commit**

```bash
git add hooks/use-streaming-turn.ts
git commit -m "feat(ui): useStreamingTurn hook

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 9: Caveat rendering in `AnswerText`

**Files:**
- Modify: `components/citation-list.tsx`
- Test: `components/answer-text.test.tsx` (create)

- [ ] **Step 1: Write the failing test**

Create `components/answer-text.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AnswerText } from "./citation-list";

describe("AnswerText caveat", () => {
  it("renders a trailing ⚠️ line as a separate amber caveat", () => {
    const text = "The deploy failed [C1].\n\n⚠️ Parts of this answer may not be fully supported by your sources — please verify against the citations below.";
    render(<AnswerText text={text} citations={[]} />);
    const caveat = screen.getByText(/may not be fully supported/i);
    expect(caveat.className).toMatch(/amber/);
    // The body text is rendered separately (not inside the caveat node).
    expect(screen.getByText(/The deploy failed/i)).toBeTruthy();
  });

  it("renders normally when there is no caveat", () => {
    render(<AnswerText text="A plain grounded answer [C1]." citations={[]} />);
    expect(screen.queryByText(/may not be fully supported/i)).toBeNull();
  });
});
```

> If `@testing-library/react` isn't already a dev dependency, install it first: `npm i -D @testing-library/react @testing-library/jest-dom` and ensure `vitest.config.ts` uses the `jsdom` environment (check the existing config; the citation tests may already set this up).

- [ ] **Step 2: Run it to verify it fails**

Run: `npx vitest run components/answer-text.test.tsx`
Expected: FAIL — the caveat is rendered inline by ReactMarkdown, not as an amber node.

- [ ] **Step 3: Split the caveat in `AnswerText`**

In `components/citation-list.tsx`, modify `AnswerText` to peel off a trailing `⚠️` paragraph before markdown rendering. Replace the `return (...)` at the end of `AnswerText` with:

```tsx
  // The pipeline appends a soft-grounding caveat as a trailing "⚠️ …" paragraph. Render it
  // separately in amber so it reads as a warning, not body copy — and so the live stream and
  // the post-refresh canonical text render identically.
  const marker = "\n\n⚠️";
  const idx = text.lastIndexOf(marker);
  const body = idx >= 0 ? text.slice(0, idx) : text;
  const caveat = idx >= 0 ? text.slice(idx + 2).trim() : null;

  return (
    <div className="text-sm text-foreground">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {body}
      </ReactMarkdown>
      {caveat ? <p className="mt-2 text-sm font-medium text-amber-600">{caveat}</p> : null}
    </div>
  );
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `npx vitest run components/answer-text.test.tsx`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add components/citation-list.tsx components/answer-text.test.tsx
git commit -m "feat(ui): render soft-grounding caveat as an amber line

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 10: Streaming thread (live render + new-chat auto-start)

**Files:**
- Modify: `app/(authed)/c/[id]/thread.tsx`

- [ ] **Step 1: Replace the thread with the streaming version**

Replace the entire contents of `app/(authed)/c/[id]/thread.tsx` with:

```tsx
"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { PromptBox } from "@/components/ui/chatgpt-prompt-input";
import { AnswerText, CitationList, ConfidenceBadge } from "@/components/citation-list";
import { useStreamingTurn } from "@/hooks/use-streaming-turn";
import type { ConversationMessage } from "@/lib/types";

const PHASE_LABEL: Record<string, string> = {
  retrieving: "Searching your sources…",
  reranking: "Ranking the best matches…",
  generating: "Writing the answer…",
};

export function Thread({
  conversationId, title, initial,
}: { conversationId: string; title: string | null; initial: ConversationMessage[] }) {
  const router = useRouter();
  const stream = useStreamingTurn(conversationId, () => router.refresh());
  const [input, setInput] = useState("");
  const [echo, setEcho] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const autostarted = useRef(false);

  // The create flow persists the first user message with no reply. A trailing user message
  // therefore means "generate for this" — auto-start the stream once.
  const trailingUser = initial.length > 0 && initial[initial.length - 1].role === "user";
  useEffect(() => {
    if (trailingUser && !autostarted.current && stream.phase === "idle") {
      autostarted.current = true;
      void stream.start(initial[initial.length - 1].content);
    }
  }, [trailingUser, initial, stream]);

  // After router.refresh() pulls canonical state (the assistant message now in `initial`),
  // clear the local echo + stream draft so nothing renders twice.
  useEffect(() => {
    setEcho(null);
    stream.reset();
    autostarted.current = false;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initial.length]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [initial.length, stream.draftText, stream.phase, echo]);

  const submit = () => {
    const text = input.trim();
    if (!text || stream.streaming) return;
    setEcho(text);
    setInput("");
    void stream.start(text);
  };

  // A typed follow-up echoes locally; the new-chat trailing message is already in `initial`.
  const showEcho = echo && !trailingUser;
  // Keep the finished answer on screen between `done` and router.refresh() landing.
  const showCompleted = stream.phase === "done" && stream.draftText;

  return (
    <div className="relative h-full">
      <div className="absolute inset-0 overflow-y-auto">
        <div className="mx-auto w-full max-w-3xl space-y-6 px-4 pb-40 pt-6 sm:px-6">
          {initial.map((m, i) => <Message key={i} m={m} />)}
          {showEcho ? <UserBubble content={echo!} /> : null}

          {stream.streaming ? (
            stream.draftText ? (
              <div className="space-y-2">
                <AnswerText text={stream.draftText} citations={stream.citations} />
                <span className="inline-block h-4 w-1.5 animate-pulse bg-foreground align-middle" />
              </div>
            ) : (
              <p className="flex items-center gap-2 text-sm text-muted-foreground">
                <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-muted-foreground" />
                {PHASE_LABEL[stream.phase] ?? "Thinking…"}
              </p>
            )
          ) : null}

          {showCompleted ? (
            <Message m={{ role: "assistant", content: stream.draftText, citations: stream.citations,
                          confidence: stream.confidence, is_fallback: stream.isFallback }} />
          ) : null}

          {stream.phase === "error" ? (
            <p className="text-sm text-red-600">
              {stream.error}{" "}
              <button
                type="button"
                className="underline"
                onClick={() => {
                  const retryText = echo ?? (trailingUser ? initial[initial.length - 1].content : "");
                  if (retryText) void stream.start(retryText);
                }}
              >
                Retry
              </button>
            </p>
          ) : null}

          <div ref={bottomRef} />
        </div>
      </div>

      <div className="absolute inset-x-0 bottom-0">
        <div className="mx-auto w-full max-w-3xl bg-gradient-to-t from-background via-background to-transparent px-4 pt-6 pb-3 sm:px-6">
          <form onSubmit={(e) => { e.preventDefault(); submit(); }}>
            <PromptBox
              name="message"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              disabled={stream.streaming}
              compact
            />
          </form>
          <p className="mt-2 text-center text-xs text-muted-foreground">
            Answers are grounded in your corpus — verify the cited sources.
          </p>
        </div>
      </div>
    </div>
  );
}

function Message({ m }: { m: ConversationMessage }) {
  if (m.role === "user") return <UserBubble content={m.content} />;
  if (m.is_fallback && m.citations.length === 0) {
    return <p className="text-sm font-medium text-amber-600">{m.content}</p>;
  }
  return (
    <div className="space-y-2">
      <AnswerText text={m.content} citations={m.citations} />
      {m.confidence ? <div className="flex"><ConfidenceBadge score={m.confidence} /></div> : null}
      <CitationList citations={m.citations} />
    </div>
  );
}

function UserBubble({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[80%] whitespace-pre-wrap rounded-3xl bg-muted px-4 py-2.5 text-sm text-foreground">
        {content}
      </div>
    </div>
  );
}
```

- [ ] **Step 2: Type check**

Run: `npx tsc --noEmit`
Expected: clean.

- [ ] **Step 3: Commit**

```bash
git add "app/(authed)/c/[id]/thread.tsx"
git commit -m "feat(ui): live-streaming thread with new-chat auto-start

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 11: Retire the one-shot send path

**Files:**
- Modify: `app/(authed)/c/[id]/actions.ts` (no longer used by the thread — delete or keep as dead code?)

- [ ] **Step 1: Remove the now-unused server action**

The thread no longer imports `sendInThread`. Delete `app/(authed)/c/[id]/actions.ts` (the streaming hook replaces it). Leave `lib/backend.ts`/`lib/rag-client.ts` `sendMessage` in place — the non-stream `POST …/messages` backend endpoint still exists as a fallback and removing the client method is out of scope.

Run: `rm "app/(authed)/c/[id]/actions.ts"`

- [ ] **Step 2: Confirm nothing else imports it**

Run: `grep -rn "sendInThread\|./actions" "app/(authed)/c/[id]" || echo "clean"`
Expected: `clean`.

- [ ] **Step 3: Type check + full frontend test + lint**

Run: `npx tsc --noEmit && npx vitest run && npm run lint`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "chore(ui): remove one-shot thread send action (replaced by streaming)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Final verification (both repos)

- [ ] **Backend:** from BACKEND dir — `ruff check src tests && mypy src && python -m pytest`. Expected: all green.
- [ ] **Frontend:** from FRONTEND dir — `npx tsc --noEmit && npx vitest run && npm run lint`. Expected: all green.
- [ ] **Manual (requires both apps running + a corpus):**
  - New chat: submit a question → the user bubble + "Searching your sources…" appear **immediately on the thread page** (no teleport pause), then the answer streams token-by-token.
  - Follow-up: typing in the thread streams the reply live with citations appearing on completion.
  - Borderline answer: streams the answer, then shows the amber caveat line + citations (not a blanket decline).
  - Out-of-corpus question: hard-declines with the amber "Insufficient evidence" message and **no** streamed tokens.

---

## Notes for the implementer

- **Condenser dependency in tests:** `QuestionCondenser` may call the LLM for follow-ups but short-circuits for the first turn (no history). In `tests/test_chat_stream.py` the scripted condenser response only matters if history is non-empty; the first-turn tests don't depend on it.
- **`access_roles`:** `principal.access_roles` is the attribute used by the existing `post_message`/`create` routes — reuse exactly that.
- **No caching on the streamed path:** `answer_stream` deliberately does not touch the response cache (the cached `answer()` path is unchanged for `/query`).
- **Trailing-user resume caveat:** if a turn's stream fails (leaving a trailing user message) and the user then types a *different* follow-up, resume regenerates the older message. Acceptable for v1; the failed turn also auto-retries on reload.
```
