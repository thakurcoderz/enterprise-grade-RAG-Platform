# ChatGPT-style RAG Console Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the single-shot Ask UI into a persistent, multi-turn ChatGPT-style RAG console — conversations stored in the backend DB, history-aware follow-ups, conversation-list sidebar + New chat, the `PromptBox` input, `sidebar-03`/`login-05` blocks, and a font/theme cleanup.

**Architecture:** Backend adds `conversations` + `conversation_messages` tables, a question-condenser (rewrites a follow-up + recent history into a standalone query via one cheap OpenRouter call), a turn-orchestration service that reuses the existing `RagPipeline.answer` unchanged, and six RBAC-scoped `/conversations` endpoints. Frontend adds BFF client methods, a sidebar with the conversation list, an empty-state page, a thread view at `/c/[id]`, and re-skins login + input with shadcn blocks.

**Tech Stack:** Python 3.12, FastAPI, async SQLAlchemy 2 + Alembic, Postgres, pytest/testcontainers (backend); Next.js 16, React 19, TypeScript, Tailwind v4, shadcn/ui, Vitest (frontend).

---

## Repo conventions (read first)

Two repos. Every task says which one. Use these absolute roots:

- **BACKEND** = `/Users/thakurcoder/development/personal/python/enterprise_grade_retrieval_augmented_generation` (Python package `rag`, branch off `main`)
- **CONSOLE** = `/Users/thakurcoder/development/personal/poc/enterprise_grade_retrieval_augmented_generation_ui` (Next.js, branch `feat/rag-ui-build` — continue on a new branch `feat/chat-console`)

Before starting, create working branches:

```bash
cd /Users/thakurcoder/development/personal/python/enterprise_grade_retrieval_augmented_generation && git checkout -b feat/conversations
cd /Users/thakurcoder/development/personal/poc/enterprise_grade_retrieval_augmented_generation_ui && git checkout -b feat/chat-console
```

Backend test command (DB-touching tests use testcontainers, already configured): `pytest -q`.
Backend lint/type: `ruff check src tests && mypy src`.
Frontend: `npx tsc --noEmit && npx vitest run`.

---

# PART A — BACKEND (`enterprise-grade-RAG-Platform`)

## Task A1: ORM models for conversations + messages

**Files:**
- Modify: `BACKEND/src/rag/db/models.py` (append two classes)
- Test: `BACKEND/tests/test_conversation_models.py` (new)

- [ ] **Step 1: Write the failing test**

Create `BACKEND/tests/test_conversation_models.py`:

```python
from rag.db.models import ConversationRow, MessageRow


def test_conversation_table_shape():
    cols = ConversationRow.__table__.columns
    assert ConversationRow.__tablename__ == "conversations"
    assert {"conversation_id", "tenant_id", "user_subject", "title",
            "created_at", "updated_at", "deleted_at"} <= set(cols.keys())
    assert "conversation_id" in [c.name for c in cols if c.primary_key]


def test_message_table_shape():
    cols = MessageRow.__table__.columns
    assert MessageRow.__tablename__ == "conversation_messages"
    assert {"message_id", "conversation_id", "seq", "role", "content",
            "citations", "confidence", "is_fallback", "created_at"} <= set(cols.keys())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $BACKEND && pytest tests/test_conversation_models.py -q`
Expected: FAIL — `ImportError: cannot import name 'ConversationRow'`.

- [ ] **Step 3: Implement the models**

Append to `BACKEND/src/rag/db/models.py` (the `Boolean` import is new — add it to the existing `from sqlalchemy import (...)` block):

```python
class ConversationRow(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_owner", "tenant_id", "user_subject"),
    )

    conversation_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    user_subject: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    messages: Mapped[list[MessageRow]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )


class MessageRow(Base):
    __tablename__ = "conversation_messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uq_messages_conversation_seq"),
        Index("ix_messages_conversation", "conversation_id"),
    )

    message_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict]] = mapped_column(JSONB, nullable=False, default=list)
    confidence: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    is_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    conversation: Mapped[ConversationRow] = relationship(back_populates="messages")
```

Add `Boolean` to the imports: change `from sqlalchemy import (ARRAY, DateTime, Float, ...)` to also include `Boolean`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd $BACKEND && pytest tests/test_conversation_models.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/db/models.py tests/test_conversation_models.py
git commit -m "feat(db): conversation + message ORM models"
```

---

## Task A2: Alembic migration for the new tables

**Files:**
- Create: `BACKEND/src/rag/db/migrations/versions/<rev>_conversations.py`

- [ ] **Step 1: Find the current head revision**

Run: `cd $BACKEND && alembic heads`
Note the revision id printed (the initial schema `bb0f50237b69`). This is the `down_revision`.

- [ ] **Step 2: Generate a blank revision file**

Run: `cd $BACKEND && alembic revision -m "conversations and messages"`
This prints the new file path under `src/rag/db/migrations/versions/`. Open it.

- [ ] **Step 3: Fill in upgrade/downgrade**

Replace the generated `upgrade()`/`downgrade()` bodies (keep the auto-generated `revision`/`down_revision` header — confirm `down_revision = "bb0f50237b69"`):

```python
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("conversation_id", sa.String(length=32), primary_key=True),
        sa.Column("tenant_id", sa.String(length=128), nullable=False, server_default="default"),
        sa.Column("user_subject", sa.String(length=512), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_conversations_owner", "conversations", ["tenant_id", "user_subject"])
    op.create_table(
        "conversation_messages",
        sa.Column("message_id", sa.String(length=32), primary_key=True),
        sa.Column("conversation_id", sa.String(length=32),
                  sa.ForeignKey("conversations.conversation_id", ondelete="CASCADE"), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("citations", JSONB(), nullable=False, server_default="[]"),
        sa.Column("confidence", JSONB(), nullable=True),
        sa.Column("is_fallback", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("conversation_id", "seq", name="uq_messages_conversation_seq"),
    )
    op.create_index("ix_messages_conversation", "conversation_messages", ["conversation_id"])


def downgrade() -> None:
    op.drop_index("ix_messages_conversation", table_name="conversation_messages")
    op.drop_table("conversation_messages")
    op.drop_index("ix_conversations_owner", table_name="conversations")
    op.drop_table("conversations")
```

- [ ] **Step 4: Verify the migration round-trips**

Run (requires the dev Postgres up — `docker compose up -d postgres`):
```bash
cd $BACKEND && alembic upgrade head && alembic downgrade -1 && alembic upgrade head
```
Expected: no errors; tables created, dropped, recreated.

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/db/migrations/versions/
git commit -m "feat(db): migration for conversations + messages"
```

---

## Task A3: ConversationRepository

**Files:**
- Create: `BACKEND/src/rag/db/conversation_repo.py`
- Test: `BACKEND/tests/test_conversation_repo.py` (testcontainers PG — mirror existing DB tests)

- [ ] **Step 1: Write the failing test**

Look at an existing testcontainers DB test (e.g. find one with `grep -rl testcontainers tests/`) to copy the session fixture pattern exactly. Then create `BACKEND/tests/test_conversation_repo.py` using that same fixture (named `session` below — rename to match the existing fixture):

```python
import pytest
from rag.db.conversation_repo import ConversationRepository


@pytest.mark.asyncio
async def test_create_list_get_scoped_by_owner(session):
    repo = ConversationRepository(session)
    conv = await repo.create(tenant_id="t1", user_subject="alice", title="Hi")
    await session.commit()

    listed = await repo.list_for(tenant_id="t1", user_subject="alice")
    assert [c.conversation_id for c in listed] == [conv.conversation_id]
    # other user sees nothing
    assert await repo.list_for(tenant_id="t1", user_subject="bob") == []
    # get enforces ownership
    assert await repo.get(conv.conversation_id, tenant_id="t1", user_subject="bob") is None
    got = await repo.get(conv.conversation_id, tenant_id="t1", user_subject="alice")
    assert got is not None and got.title == "Hi"


@pytest.mark.asyncio
async def test_append_messages_increments_seq(session):
    repo = ConversationRepository(session)
    conv = await repo.create(tenant_id="t1", user_subject="alice", title=None)
    await repo.add_message(conv.conversation_id, role="user", content="q1")
    await repo.add_message(
        conv.conversation_id, role="assistant", content="a1",
        citations=[{"label": "C1"}], confidence={"value": 0.8}, is_fallback=False,
    )
    await session.commit()
    msgs = await repo.messages(conv.conversation_id)
    assert [m.seq for m in msgs] == [1, 2]
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].citations == [{"label": "C1"}]


@pytest.mark.asyncio
async def test_soft_delete_hides_from_list(session):
    repo = ConversationRepository(session)
    conv = await repo.create(tenant_id="t1", user_subject="alice", title=None)
    await session.commit()
    await repo.soft_delete(conv.conversation_id, tenant_id="t1", user_subject="alice")
    await session.commit()
    assert await repo.list_for(tenant_id="t1", user_subject="alice") == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $BACKEND && pytest tests/test_conversation_repo.py -q`
Expected: FAIL — `ModuleNotFoundError: rag.db.conversation_repo`.

- [ ] **Step 3: Implement the repository**

Create `BACKEND/src/rag/db/conversation_repo.py`:

```python
"""Repository for chat conversations + messages, scoped to the owning principal.

Ownership invariant: every read/write is filtered by ``(tenant_id, user_subject)`` so a
caller can only touch its own conversations — a mismatch reads as "not found", never another
user's data. Does not commit; the caller controls the transaction boundary.
"""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import ConversationRow, MessageRow


def _new_id() -> str:
    return uuid.uuid4().hex[:32]


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self, *, tenant_id: str, user_subject: str, title: str | None
    ) -> ConversationRow:
        row = ConversationRow(
            conversation_id=_new_id(),
            tenant_id=tenant_id,
            user_subject=user_subject,
            title=title,
        )
        self._session.add(row)
        await self._session.flush()
        return row

    async def get(
        self, conversation_id: str, *, tenant_id: str, user_subject: str
    ) -> ConversationRow | None:
        stmt = select(ConversationRow).where(
            ConversationRow.conversation_id == conversation_id,
            ConversationRow.tenant_id == tenant_id,
            ConversationRow.user_subject == user_subject,
            ConversationRow.deleted_at.is_(None),
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_for(
        self, *, tenant_id: str, user_subject: str
    ) -> list[ConversationRow]:
        stmt = (
            select(ConversationRow)
            .where(
                ConversationRow.tenant_id == tenant_id,
                ConversationRow.user_subject == user_subject,
                ConversationRow.deleted_at.is_(None),
            )
            .order_by(ConversationRow.updated_at.desc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def messages(self, conversation_id: str) -> list[MessageRow]:
        stmt = (
            select(MessageRow)
            .where(MessageRow.conversation_id == conversation_id)
            .order_by(MessageRow.seq.asc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def add_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        citations: list[dict] | None = None,
        confidence: dict | None = None,
        is_fallback: bool = False,
    ) -> MessageRow:
        next_seq = await self._next_seq(conversation_id)
        row = MessageRow(
            message_id=_new_id(),
            conversation_id=conversation_id,
            seq=next_seq,
            role=role,
            content=content,
            citations=citations or [],
            confidence=confidence,
            is_fallback=is_fallback,
        )
        self._session.add(row)
        # Touch the conversation so it sorts to the top of the list.
        conv = await self._session.get(ConversationRow, conversation_id)
        if conv is not None:
            conv.updated_at = func.now()
        await self._session.flush()
        return row

    async def set_title(self, conversation_id: str, title: str) -> None:
        conv = await self._session.get(ConversationRow, conversation_id)
        if conv is not None:
            conv.title = title
        await self._session.flush()

    async def soft_delete(
        self, conversation_id: str, *, tenant_id: str, user_subject: str
    ) -> bool:
        conv = await self.get(conversation_id, tenant_id=tenant_id, user_subject=user_subject)
        if conv is None:
            return False
        conv.deleted_at = func.now()
        await self._session.flush()
        return True

    async def _next_seq(self, conversation_id: str) -> int:
        stmt = select(func.coalesce(func.max(MessageRow.seq), 0)).where(
            MessageRow.conversation_id == conversation_id
        )
        return int((await self._session.execute(stmt)).scalar_one()) + 1
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd $BACKEND && pytest tests/test_conversation_repo.py -q`
Expected: PASS (3 passed). If the fixture name differs, align the test's fixture name with the existing DB test fixture.

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/db/conversation_repo.py tests/test_conversation_repo.py
git commit -m "feat(db): ConversationRepository with owner-scoped CRUD + messages"
```

---

## Task A4: Question condenser

**Files:**
- Create: `BACKEND/src/rag/generation/condense.py`
- Test: `BACKEND/tests/test_condense.py`

- [ ] **Step 1: Write the failing test**

Create `BACKEND/tests/test_condense.py`:

```python
import pytest
from rag.generation.condense import QuestionCondenser


class _FakeLLM:
    def __init__(self, reply: str = "standalone?", boom: bool = False):
        self.reply, self.boom, self.calls = reply, boom, 0

    async def complete(self, *, system: str, user: str, max_tokens: int) -> str:
        self.calls += 1
        if self.boom:
            raise RuntimeError("provider down")
        return self.reply


@pytest.mark.asyncio
async def test_no_history_returns_question_verbatim_without_llm():
    llm = _FakeLLM()
    c = QuestionCondenser(llm)
    assert await c.condense([], "What is the refund policy?") == "What is the refund policy?"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_with_history_rewrites_via_llm():
    llm = _FakeLLM(reply="refund policy for digital goods")
    c = QuestionCondenser(llm)
    out = await c.condense(
        [("user", "What is the refund policy?"), ("assistant", "...")],
        "and for digital goods?",
    )
    assert out == "refund policy for digital goods"
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_provider_error_falls_back_to_raw_question():
    llm = _FakeLLM(boom=True)
    c = QuestionCondenser(llm)
    out = await c.condense([("user", "a"), ("assistant", "b")], "and then?")
    assert out == "and then?"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $BACKEND && pytest tests/test_condense.py -q`
Expected: FAIL — `ModuleNotFoundError: rag.generation.condense`.

- [ ] **Step 3: Implement the condenser**

Create `BACKEND/src/rag/generation/condense.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd $BACKEND && pytest tests/test_condense.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/generation/condense.py tests/test_condense.py
git commit -m "feat(generation): history-aware question condenser"
```

---

## Task A5: Turn-orchestration service

**Files:**
- Create: `BACKEND/src/rag/chat/__init__.py` (empty)
- Create: `BACKEND/src/rag/chat/service.py`
- Test: `BACKEND/tests/test_chat_service.py`

- [ ] **Step 1: Write the failing test**

Create `BACKEND/tests/test_chat_service.py`:

```python
import pytest
from rag.chat.service import run_turn, title_for
from rag.domain.models import Answer, Citation, ConfidenceScore


def test_title_for_truncates_on_word_boundary():
    assert title_for("hi") == "hi"
    long = "What is the company refund policy for international digital purchases exactly"
    t = title_for(long)
    assert len(t) <= 60 and not t.endswith(" ")


class _FakeRepo:
    def __init__(self):
        self.added = []
        self._history = [("user", "first?"), ("assistant", "ans")]

    async def messages(self, conversation_id):
        class _M:
            def __init__(self, role, content):
                self.role, self.content = role, content
        return [_M(r, c) for r, c in self._history]

    async def add_message(self, conversation_id, *, role, content, citations=None,
                          confidence=None, is_fallback=False):
        rec = dict(role=role, content=content, citations=citations,
                   confidence=confidence, is_fallback=is_fallback)
        self.added.append(rec)
        return rec


class _FakeCondenser:
    def __init__(self): self.seen = None
    async def condense(self, history, question):
        self.seen = (list(history), question)
        return "STANDALONE"


class _FakePipeline:
    def __init__(self, answer): self.answer_obj, self.seen_query = answer, None
    async def answer(self, query, *, tenant_id, access_roles, trace_id):
        self.seen_query = query
        return self.answer_obj


@pytest.mark.asyncio
async def test_run_turn_condenses_persists_user_then_assistant():
    answer = Answer(
        query="STANDALONE", text="Because [C1].",
        citations=[Citation(chunk_id="x", document_id="d", label="C1")],
        confidence=ConfidenceScore(value=0.7, freshness=0.5, source_quality=0.5,
                                   retriever_agreement=0.5, semantic_alignment=0.5),
        is_fallback=False,
    )
    repo, condenser, pipeline = _FakeRepo(), _FakeCondenser(), _FakePipeline(answer)
    result = await run_turn(
        repo, condenser, pipeline,
        conversation_id="c1", tenant_id="t1", access_roles=["eng"],
        text="and its limits?", trace_id="tr",
    )
    # retrieval ran on the condensed query
    assert pipeline.seen_query == "STANDALONE"
    # user msg persisted first (raw text), then assistant
    assert [m["role"] for m in repo.added] == ["user", "assistant"]
    assert repo.added[0]["content"] == "and its limits?"
    assert repo.added[1]["content"] == "Because [C1]."
    assert repo.added[1]["citations"] == [{"chunk_id": "x", "document_id": "d",
                                           "source_uri": None, "label": "C1", "quote": None}]
    assert result.role == "assistant"
    assert result.is_fallback is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $BACKEND && pytest tests/test_chat_service.py -q`
Expected: FAIL — `ModuleNotFoundError: rag.chat.service`.

- [ ] **Step 3: Implement the service**

Create `BACKEND/src/rag/chat/__init__.py` (empty file).

Create `BACKEND/src/rag/chat/service.py`:

```python
"""Chat turn orchestration: condense → retrieve/generate → persist.

Reuses :class:`~rag.retrieval.pipeline.RagPipeline` unchanged. The user message is persisted
with the *raw* text the user typed; retrieval uses the *condensed* standalone query.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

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
    async def messages(self, conversation_id: str): ...
    async def add_message(self, conversation_id: str, *, role: str, content: str,
                          citations: list[dict] | None = ..., confidence: dict | None = ...,
                          is_fallback: bool = ...): ...


@dataclass(slots=True)
class TurnResult:
    role: str
    content: str
    citations: list[dict]
    confidence: dict | None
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd $BACKEND && pytest tests/test_chat_service.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/chat/ tests/test_chat_service.py
git commit -m "feat(chat): turn-orchestration service + auto-title"
```

---

## Task A6: Wire session factory + condenser into AppContext & deps

**Files:**
- Modify: `BACKEND/src/rag/bootstrap.py`
- Modify: `BACKEND/src/rag/api/app.py`
- Modify: `BACKEND/src/rag/api/deps.py`

- [ ] **Step 1: Add session_factory + condenser to AppContext**

In `BACKEND/src/rag/bootstrap.py`:
- Add import: `from rag.generation.condense import QuestionCondenser`
- In the `AppContext` dataclass, add two fields after `cache`:
  ```python
      condenser: QuestionCondenser
      session_factory: object  # async_sessionmaker[AsyncSession]
  ```
- In `AppContext.create`, the local `session_factory` already exists; build the condenser from the existing `embedder` and pass both into the returned `cls(...)`:
  ```python
          condenser = QuestionCondenser(embedder)
  ```
  Then in the `return cls(...)` call add: `condenser=condenser, session_factory=session_factory,`

- [ ] **Step 2: Stash them on app.state in the lifespan**

In `BACKEND/src/rag/api/app.py`, inside `lifespan` where the other `app_.state.*` are set (the `if build_context:` block), add:
```python
            app_.state.session_factory = context.session_factory
            app_.state.condenser = context.condenser
```

- [ ] **Step 3: Add dependencies**

Append to `BACKEND/src/rag/api/deps.py`:
```python
from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.conversation_repo import ConversationRepository
from rag.generation.condense import QuestionCondenser


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory = getattr(request.app.state, "session_factory", None)
    if factory is None:  # pragma: no cover - startup failure
        raise HTTPException(status_code=503, detail="database unavailable")
    async with factory() as session:
        yield session


def get_condenser(request: Request) -> QuestionCondenser:
    condenser = getattr(request.app.state, "condenser", None)
    if not isinstance(condenser, QuestionCondenser):  # pragma: no cover
        raise HTTPException(status_code=503, detail="condenser unavailable")
    return condenser
```

- [ ] **Step 4: Verify nothing broke**

Run: `cd $BACKEND && ruff check src && mypy src && pytest -q`
Expected: green (existing tests still pass; new modules importable).

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/bootstrap.py src/rag/api/app.py src/rag/api/deps.py
git commit -m "feat(api): expose session factory + condenser to routes"
```

---

## Task A7: /conversations routes

**Files:**
- Create: `BACKEND/src/rag/api/routes/conversations.py`
- Modify: `BACKEND/src/rag/api/app.py` (register router)
- Test: `BACKEND/tests/test_conversations_api.py`

- [ ] **Step 1: Write the failing test**

Look at `BACKEND/tests/test_api_routes.py` for the existing app-factory + principal-override + fake-pipeline pattern, and copy its setup. Then create `BACKEND/tests/test_conversations_api.py` overriding `get_session`, `get_condenser`, `get_rag_pipeline`, and `get_current_principal` with fakes (no DB, no network):

```python
import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_condenser, get_rag_pipeline, get_session
from rag.config import get_settings
from rag.domain.models import Answer, Citation, ConfidenceScore


class _FakeCondenser:
    async def condense(self, history, question):
        return question


class _FakePipeline:
    async def answer(self, query, *, tenant_id, access_roles, trace_id):
        return Answer(
            query=query, text="Grounded [C1].",
            citations=[Citation(chunk_id="c", document_id="d", label="C1")],
            confidence=ConfidenceScore(value=0.6, freshness=0.5, source_quality=0.5,
                                       retriever_agreement=0.5, semantic_alignment=0.5),
        )


@pytest.fixture
def client():
    app = create_app(get_settings(), build_context=False)
    app.dependency_overrides[get_current_principal] = lambda: Principal(
        subject="alice", tenant_id="t1", roles=["eng"], is_admin=False
    )
    app.dependency_overrides[get_condenser] = lambda: _FakeCondenser()
    app.dependency_overrides[get_rag_pipeline] = lambda: _FakePipeline()
    # in-memory fake repo via a fake session-bound dependency
    from tests._fake_conv_repo import install_fake_conversation_repo
    install_fake_conversation_repo(app)
    with TestClient(app) as c:
        yield c


def test_create_then_list_then_get(client):
    created = client.post("/conversations", json={"first_message": "What is X?"}).json()
    cid = created["conversation_id"]
    assert created["title"] == "What is X?"
    assert created["messages"][0]["role"] == "user"
    assert created["messages"][1]["role"] == "assistant"

    listed = client.get("/conversations").json()
    assert any(c["conversation_id"] == cid for c in listed["conversations"])

    got = client.get(f"/conversations/{cid}").json()
    assert len(got["messages"]) == 2


def test_turn_appends_and_returns_assistant(client):
    cid = client.post("/conversations", json={}).json()["conversation_id"]
    resp = client.post(f"/conversations/{cid}/messages", json={"text": "hello"}).json()
    assert resp["role"] == "assistant"
    assert resp["citations"][0]["label"] == "C1"


def test_get_other_conversation_is_404(client):
    assert client.get("/conversations/does-not-exist").status_code == 404
```

Create the in-memory fake repo helper `BACKEND/tests/_fake_conv_repo.py`:

```python
"""In-memory ConversationRepository for hermetic route tests (no DB)."""

from rag.api.deps import get_session
from rag.api.routes import conversations as conv_routes


class _Conv:
    def __init__(self, cid, tenant_id, user_subject, title):
        self.conversation_id, self.tenant_id = cid, tenant_id
        self.user_subject, self.title = user_subject, title
        self.deleted_at = None
        import datetime
        self.created_at = self.updated_at = datetime.datetime.now(datetime.timezone.utc)


class _Msg:
    def __init__(self, mid, seq, role, content, citations, confidence, is_fallback):
        self.message_id, self.seq, self.role, self.content = mid, seq, role, content
        self.citations, self.confidence, self.is_fallback = citations, confidence, is_fallback
        import datetime
        self.created_at = datetime.datetime.now(datetime.timezone.utc)


class FakeConversationRepository:
    _store: dict = {}
    _msgs: dict = {}

    def __init__(self, *_args, **_kwargs):
        pass

    async def create(self, *, tenant_id, user_subject, title):
        import uuid
        cid = uuid.uuid4().hex[:32]
        self._store[cid] = _Conv(cid, tenant_id, user_subject, title)
        self._msgs[cid] = []
        return self._store[cid]

    async def get(self, conversation_id, *, tenant_id, user_subject):
        c = self._store.get(conversation_id)
        if c and c.tenant_id == tenant_id and c.user_subject == user_subject and not c.deleted_at:
            return c
        return None

    async def list_for(self, *, tenant_id, user_subject):
        return [c for c in self._store.values()
                if c.tenant_id == tenant_id and c.user_subject == user_subject and not c.deleted_at]

    async def messages(self, conversation_id):
        return list(self._msgs.get(conversation_id, []))

    async def add_message(self, conversation_id, *, role, content, citations=None,
                          confidence=None, is_fallback=False):
        seq = len(self._msgs[conversation_id]) + 1
        import uuid
        m = _Msg(uuid.uuid4().hex[:32], seq, role, content, citations or [], confidence, is_fallback)
        self._msgs[conversation_id].append(m)
        return m

    async def set_title(self, conversation_id, title):
        self._store[conversation_id].title = title

    async def soft_delete(self, conversation_id, *, tenant_id, user_subject):
        c = await self.get(conversation_id, tenant_id=tenant_id, user_subject=user_subject)
        if not c:
            return False
        c.deleted_at = True
        return True


def install_fake_conversation_repo(app):
    FakeConversationRepository._store = {}
    FakeConversationRepository._msgs = {}
    # The route builds its repo from get_session via _repo_from_session; override that.
    app.dependency_overrides[conv_routes.get_conversation_repo] = lambda: FakeConversationRepository()
    app.dependency_overrides[get_session] = lambda: iter([None])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $BACKEND && pytest tests/test_conversations_api.py -q`
Expected: FAIL — route module / `get_conversation_repo` missing.

- [ ] **Step 3: Implement the routes**

Create `BACKEND/src/rag/api/routes/conversations.py`:

```python
"""Conversation endpoints: persistent, multi-turn, owner-scoped chat over the RAG corpus.

Ownership (tenant + subject) comes from the verified principal; a conversation belonging to
another user reads as 404 so existence is never leaked. Each turn condenses the follow-up
against history, then runs the standard grounded pipeline.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_condenser, get_rag_pipeline, get_session
from rag.chat.service import TurnResult, run_turn, title_for
from rag.db.conversation_repo import ConversationRepository
from rag.generation.condense import QuestionCondenser
from rag.retrieval.pipeline import RagPipeline

router = APIRouter(prefix="/conversations", tags=["conversations"])


def get_conversation_repo(session: AsyncSession = Depends(get_session)) -> ConversationRepository:
    return ConversationRepository(session)


class CreateConversationRequest(BaseModel):
    first_message: str | None = Field(
        default=None, description="Optional first user message; if present, runs one turn."
    )


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, description="The user's message for this turn.")


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=512)


class MessageOut(BaseModel):
    message_id: str | None = None
    role: str
    content: str
    citations: list[dict] = []
    confidence: dict | None = None
    is_fallback: bool = False
    created_at: datetime | None = None


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str | None
    updated_at: datetime


class ConversationList(BaseModel):
    conversations: list[ConversationSummary]


class ConversationDetail(BaseModel):
    conversation_id: str
    title: str | None
    messages: list[MessageOut]


def _msg_out(m) -> MessageOut:
    return MessageOut(
        message_id=getattr(m, "message_id", None),
        role=m.role,
        content=m.content,
        citations=list(m.citations or []),
        confidence=m.confidence,
        is_fallback=bool(m.is_fallback),
        created_at=getattr(m, "created_at", None),
    )


async def _owned_or_404(repo, conversation_id, principal) -> object:
    conv = await repo.get(
        conversation_id, tenant_id=principal.tenant_id, user_subject=principal.subject
    )
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="conversation not found")
    return conv


@router.post("", response_model=ConversationDetail)
async def create_conversation(
    body: CreateConversationRequest,
    request: Request,
    repo: ConversationRepository = Depends(get_conversation_repo),
    condenser: QuestionCondenser = Depends(get_condenser),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_session),
) -> ConversationDetail:
    title = title_for(body.first_message) if body.first_message else None
    conv = await repo.create(
        tenant_id=principal.tenant_id, user_subject=principal.subject, title=title
    )
    if body.first_message:
        await run_turn(
            repo, condenser, pipeline,
            conversation_id=conv.conversation_id,
            tenant_id=principal.tenant_id,
            access_roles=principal.access_roles,
            text=body.first_message,
            trace_id=getattr(request.state, "trace_id", None),
        )
    if session is not None:
        await session.commit()
    messages = await repo.messages(conv.conversation_id)
    return ConversationDetail(
        conversation_id=conv.conversation_id, title=conv.title,
        messages=[_msg_out(m) for m in messages],
    )


@router.get("", response_model=ConversationList)
async def list_conversations(
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
) -> ConversationList:
    rows = await repo.list_for(tenant_id=principal.tenant_id, user_subject=principal.subject)
    return ConversationList(
        conversations=[
            ConversationSummary(conversation_id=r.conversation_id, title=r.title,
                                updated_at=r.updated_at)
            for r in rows
        ]
    )


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
) -> ConversationDetail:
    conv = await _owned_or_404(repo, conversation_id, principal)
    messages = await repo.messages(conversation_id)
    return ConversationDetail(
        conversation_id=conv.conversation_id, title=conv.title,
        messages=[_msg_out(m) for m in messages],
    )


@router.post("/{conversation_id}/messages", response_model=MessageOut)
async def post_message(
    conversation_id: str,
    body: MessageRequest,
    request: Request,
    repo: ConversationRepository = Depends(get_conversation_repo),
    condenser: QuestionCondenser = Depends(get_condenser),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_session),
) -> MessageOut:
    await _owned_or_404(repo, conversation_id, principal)
    result: TurnResult = await run_turn(
        repo, condenser, pipeline,
        conversation_id=conversation_id,
        tenant_id=principal.tenant_id,
        access_roles=principal.access_roles,
        text=body.text,
        trace_id=getattr(request.state, "trace_id", None),
    )
    if session is not None:
        await session.commit()
    return MessageOut(
        role=result.role, content=result.content, citations=result.citations,
        confidence=result.confidence, is_fallback=result.is_fallback,
    )


@router.patch("/{conversation_id}", status_code=204)
async def rename_conversation(
    conversation_id: str,
    body: RenameRequest,
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_session),
) -> None:
    await _owned_or_404(repo, conversation_id, principal)
    await repo.set_title(conversation_id, body.title)
    if session is not None:
        await session.commit()


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_session),
) -> None:
    deleted = await repo.soft_delete(
        conversation_id, tenant_id=principal.tenant_id, user_subject=principal.subject
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="conversation not found")
    if session is not None:
        await session.commit()
```

> NOTE on `session is not None`: in hermetic route tests the `get_session` override yields `None`, so commits are skipped; in production it yields a real `AsyncSession`. The fake repo holds state in class vars so commits aren't needed there.

Register the router in `BACKEND/src/rag/api/app.py`:
- Add `conversations` to the import: `from rag.api.routes import admin, auth, conversations, health, ingest, query`
- Add `app.include_router(conversations.router)` after `app.include_router(query.router)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd $BACKEND && pytest tests/test_conversations_api.py -q`
Expected: PASS (3 passed). Then full suite + lint/type:
`cd $BACKEND && ruff check src tests && mypy src && pytest -q` → green.

- [ ] **Step 5: Commit**

```bash
cd $BACKEND && git add src/rag/api/routes/conversations.py src/rag/api/app.py tests/test_conversations_api.py tests/_fake_conv_repo.py
git commit -m "feat(api): /conversations endpoints (create/list/get/turn/rename/delete)"
```

---

# PART B — FRONTEND (`enterprise-grade-RAG-Console`)

> All Part B tasks run in **CONSOLE**. Dev server hot-reloads; keep `npm run dev` running to eyeball changes.

## Task B1: Conversation types + BFF client methods

**Files:**
- Modify: `CONSOLE/lib/types.ts`
- Modify: `CONSOLE/lib/rag-client.ts`
- Modify: `CONSOLE/lib/backend.ts`
- Test: `CONSOLE/lib/rag-client.test.ts` (extend)

- [ ] **Step 1: Add the failing test**

Append to `CONSOLE/lib/rag-client.test.ts` (match the existing fetch-mock style in that file):

```ts
test("createConversation posts first_message and returns detail", async () => {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify({ conversation_id: "c1", title: "Hi", messages: [] }),
      { status: 200, headers: { "x-trace-id": "t" } }));
  vi.stubGlobal("fetch", fetchMock);
  const out = await rag.createConversation({ first_message: "Hi" }, "tok");
  expect(out.conversation_id).toBe("c1");
  const [url, init] = fetchMock.mock.calls[0];
  expect(String(url)).toContain("/conversations");
  expect(init.method).toBe("POST");
  expect(JSON.parse(init.body)).toEqual({ first_message: "Hi" });
});

test("sendMessage posts to the conversation messages path", async () => {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify({ role: "assistant", content: "a", citations: [] }),
      { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  await rag.sendMessage("c1", { text: "hi" }, "tok");
  expect(String(fetchMock.mock.calls[0][0])).toContain("/conversations/c1/messages");
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $CONSOLE && npx vitest run lib/rag-client.test.ts`
Expected: FAIL — `rag.createConversation is not a function`.

- [ ] **Step 3: Add the types**

Append to `CONSOLE/lib/types.ts`:

```ts
export interface ConversationMessage {
  message_id?: string | null;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  confidence: ConfidenceScore | null;
  is_fallback: boolean;
  created_at?: string | null;
}

export interface ConversationDetail {
  conversation_id: string;
  title: string | null;
  messages: ConversationMessage[];
}

export interface ConversationSummary {
  conversation_id: string;
  title: string | null;
  updated_at: string;
}

export interface ConversationList {
  conversations: ConversationSummary[];
}

export interface CreateConversationRequest {
  first_message?: string;
}

export interface MessageRequest {
  text: string;
}
```

- [ ] **Step 4: Add client + BFF methods**

In `CONSOLE/lib/rag-client.ts`, extend the `rag` object (and import the new types):

```ts
  listConversations: (token: string) =>
    call<ConversationList>("/conversations", { method: "GET" }, token),
  createConversation: (b: CreateConversationRequest, token: string) =>
    call<ConversationDetail>("/conversations", json(b), token),
  getConversation: (id: string, token: string) =>
    call<ConversationDetail>(`/conversations/${id}`, { method: "GET" }, token),
  sendMessage: (id: string, b: MessageRequest, token: string) =>
    call<ConversationMessage>(`/conversations/${id}/messages`, json(b), token),
  renameConversation: (id: string, title: string, token: string) =>
    call<void>(`/conversations/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) }, token),
  deleteConversation: (id: string, token: string) =>
    call<void>(`/conversations/${id}`, { method: "DELETE" }, token),
```

Add the import line at the top of `rag-client.ts`:
```ts
import type {
  ConversationDetail, ConversationList, ConversationMessage,
  CreateConversationRequest, MessageRequest,
} from "./types";
```
(merge into the existing `import type { ... } from "./types";`).

In `CONSOLE/lib/backend.ts`, extend the `backend` object:
```ts
  listConversations: async () => rag.listConversations(await requireToken()),
  createConversation: async (b: CreateConversationRequest) => rag.createConversation(b, await requireToken()),
  getConversation: async (id: string) => rag.getConversation(id, await requireToken()),
  sendMessage: async (id: string, text: string) => rag.sendMessage(id, { text }, await requireToken()),
  renameConversation: async (id: string, title: string) => rag.renameConversation(id, title, await requireToken()),
  deleteConversation: async (id: string) => rag.deleteConversation(id, await requireToken()),
```
and add `CreateConversationRequest` to the `import type { ... } from "./types";` in `backend.ts`.

- [ ] **Step 5: Run test + commit**

Run: `cd $CONSOLE && npx vitest run lib/rag-client.test.ts && npx tsc --noEmit`
Expected: PASS, tsc clean.

```bash
cd $CONSOLE && git add lib/types.ts lib/rag-client.ts lib/backend.ts lib/rag-client.test.ts
git commit -m "feat(bff): conversation client + BFF methods"
```

---

## Task B2: Install shadcn blocks, PromptBox, fix the font

**Files:**
- Run shadcn CLI (creates files under `components/`), modify `app/layout.tsx`, `app/globals.css`
- Create: `CONSOLE/components/ui/chatgpt-prompt-input.tsx`

- [ ] **Step 1: Install the blocks + deps**

Run in `CONSOLE`:
```bash
cd $CONSOLE
npx shadcn@latest add sidebar-03 login-05 --yes
npx shadcn@latest add scroll-area dropdown-menu avatar separator --yes
npm i @radix-ui/react-tooltip
```
Expected: components written under `components/ui/` and a `components/` block file for the sidebar/login; no errors. (Radix dialog/popover may already be present from blocks; `@radix-ui/react-tooltip` is needed by PromptBox.)

- [ ] **Step 2: Add the PromptBox component (adapted)**

Create `CONSOLE/components/ui/chatgpt-prompt-input.tsx` with the **adapted** PromptBox — keep the rounded auto-growing textarea + send button; drop the tools popover, mic, and image attach/dialog (unsupported). Use the shared `cn` from `@/lib/utils`:

```tsx
"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

const SendIcon = (props: React.SVGProps<SVGSVGElement>) => (
  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" {...props}>
    <path d="M12 5.25L12 18.75" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M18.75 12L12 5.25L5.25 12" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const PromptBox = React.forwardRef<HTMLTextAreaElement, React.TextareaHTMLAttributes<HTMLTextAreaElement>>(
  ({ className, ...props }, ref) => {
    const internalRef = React.useRef<HTMLTextAreaElement>(null);
    const [value, setValue] = React.useState("");
    React.useImperativeHandle(ref, () => internalRef.current!, []);
    React.useLayoutEffect(() => {
      const ta = internalRef.current;
      if (ta) {
        ta.style.height = "auto";
        ta.style.height = `${Math.min(ta.scrollHeight, 200)}px`;
      }
    }, [value]);
    const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
      setValue(e.target.value);
      props.onChange?.(e);
    };
    const hasValue = value.trim().length > 0;
    return (
      <div className={cn("flex flex-col rounded-[28px] border bg-card p-2 shadow-sm transition-colors", className)}>
        <textarea
          ref={internalRef}
          rows={1}
          value={value}
          onChange={handleChange}
          placeholder="Ask anything about your corpus…"
          className="w-full resize-none border-0 bg-transparent p-3 text-foreground placeholder:text-muted-foreground focus:ring-0 focus-visible:outline-none min-h-12"
          {...props}
        />
        <div className="flex items-center justify-end p-1 pt-0">
          <button
            type="submit"
            disabled={!hasValue}
            className="flex h-8 w-8 items-center justify-center rounded-full bg-primary text-primary-foreground transition-colors hover:bg-primary/80 disabled:bg-muted disabled:text-muted-foreground disabled:pointer-events-none"
          >
            <SendIcon className="h-5 w-5" />
            <span className="sr-only">Send</span>
          </button>
        </div>
      </div>
    );
  },
);
PromptBox.displayName = "PromptBox";
```

- [ ] **Step 3: Fix the font wiring**

Replace `CONSOLE/app/layout.tsx` font setup to use Inter for sans + keep Geist Mono, and expose `--font-sans`:

```tsx
import type { Metadata } from "next";
import { Inter, Geist_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({ variable: "--font-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "RAG Console",
  description: "Citation-grounded answers over your document corpus.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${inter.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
```

In `CONSOLE/app/globals.css`, the `@theme inline` block maps `--font-sans: var(--font-sans)` which is now satisfied by the Inter variable above — no change needed there since `--font-sans` is now a real CSS var. Confirm `--font-sans` resolves by checking computed styles in the browser (Step 4).

- [ ] **Step 4: Verify build + font**

Run: `cd $CONSOLE && npx tsc --noEmit`
Expected: clean. Load the app; body text should now render in Inter (inspect element → `font-family` shows the Inter var, not a fallback).

- [ ] **Step 5: Commit**

```bash
cd $CONSOLE && git add -A
git commit -m "feat(ui): add sidebar-03/login-05 blocks, adapted PromptBox, fix font to Inter"
```

---

## Task B3: Conversation sidebar (replace hand-rolled)

**Files:**
- Modify: `CONSOLE/components/sidebar.tsx` (rewrite using the sidebar block primitives)
- Modify: `CONSOLE/app/(authed)/layout.tsx` (wrap in `SidebarProvider`)

- [ ] **Step 1: Rewrite the sidebar**

Inspect the installed sidebar block + `components/ui/sidebar.tsx` for the exact exported primitives (`Sidebar`, `SidebarHeader`, `SidebarContent`, `SidebarMenu`, `SidebarMenuItem`, `SidebarMenuButton`, `SidebarGroup`, `SidebarGroupLabel`, `SidebarFooter`, `SidebarProvider`, `SidebarTrigger`). Then rewrite `CONSOLE/components/sidebar.tsx` to render: header (RAG Console + persona/tenant + role badges), a "New chat" button linking to `/`, the conversation list grouped Today/Yesterday/Earlier (from `backend.listConversations()`), and a footer with the health dot, role-gated Ingest/Diagnostics links, and Sign out.

```tsx
import Link from "next/link";
import { logout } from "@/app/login/actions";
import { backend } from "@/lib/backend";
import { env } from "@/lib/env";
import type { ConversationSummary, Principal } from "@/lib/types";
import { Badge } from "@/components/ui";
import {
  Sidebar, SidebarHeader, SidebarContent, SidebarFooter,
  SidebarGroup, SidebarGroupLabel, SidebarMenu, SidebarMenuItem, SidebarMenuButton,
} from "@/components/ui/sidebar";

async function healthTone(): Promise<"good" | "bad"> {
  try {
    const res = await fetch(`${env.apiBaseUrl}/health`, { cache: "no-store" });
    return res.ok ? "good" : "bad";
  } catch {
    return "bad";
  }
}

function bucket(updatedAt: string): "Today" | "Yesterday" | "Earlier" {
  const d = new Date(updatedAt);
  const now = new Date();
  const days = Math.floor((now.getTime() - d.getTime()) / 86_400_000);
  if (days <= 0 && d.getDate() === now.getDate()) return "Today";
  if (days <= 1) return "Yesterday";
  return "Earlier";
}

export async function AppSidebar({ principal }: { principal: Principal }) {
  const [tone, list] = await Promise.all([healthTone(), backend.listConversations()]);
  const isEditor = principal.roles.includes("editor") || principal.is_admin;
  const groups: Record<string, ConversationSummary[]> = { Today: [], Yesterday: [], Earlier: [] };
  for (const c of list.conversations) groups[bucket(c.updated_at)].push(c);

  return (
    <Sidebar>
      <SidebarHeader className="gap-2 p-4">
        <p className="text-sm font-semibold">RAG Console</p>
        <p className="text-xs text-muted-foreground">{principal.subject} · {principal.tenant_id}</p>
        <div className="flex flex-wrap gap-1">
          {principal.is_admin && <Badge tone="warn">admin</Badge>}
          {principal.roles.map((r) => <Badge key={r}>{r}</Badge>)}
        </div>
        <Link href="/" className="mt-2 rounded-md border px-3 py-1.5 text-center text-sm font-medium hover:bg-accent">
          + New chat
        </Link>
      </SidebarHeader>
      <SidebarContent>
        {(["Today", "Yesterday", "Earlier"] as const).map((label) =>
          groups[label].length ? (
            <SidebarGroup key={label}>
              <SidebarGroupLabel>{label}</SidebarGroupLabel>
              <SidebarMenu>
                {groups[label].map((c) => (
                  <SidebarMenuItem key={c.conversation_id}>
                    <SidebarMenuButton asChild>
                      <Link href={`/c/${c.conversation_id}`} className="truncate">
                        {c.title ?? "Untitled chat"}
                      </Link>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroup>
          ) : null,
        )}
      </SidebarContent>
      <SidebarFooter className="gap-2 p-4 text-sm">
        {isEditor && <Link href="/ingest" className="text-muted-foreground hover:text-foreground">Ingest</Link>}
        {principal.is_admin && <Link href="/admin/diagnostics" className="text-muted-foreground hover:text-foreground">Diagnostics</Link>}
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className={`h-2 w-2 rounded-full ${tone === "good" ? "bg-green-500" : "bg-red-500"}`} />
          backend {tone === "good" ? "online" : "unreachable"}
        </div>
        <form action={logout}>
          <button className="text-xs text-muted-foreground underline hover:text-foreground">Sign out</button>
        </form>
      </SidebarFooter>
    </Sidebar>
  );
}
```

- [ ] **Step 2: Wrap the authed layout in SidebarProvider**

Rewrite `CONSOLE/app/(authed)/layout.tsx`:

```tsx
import { redirect } from "next/navigation";
import { AppSidebar } from "@/components/sidebar";
import { getPrincipal } from "@/lib/session";
import { SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar";

export default async function AuthedLayout({ children }: { children: React.ReactNode }) {
  const principal = await getPrincipal();
  if (!principal) redirect("/login");
  return (
    <SidebarProvider>
      <AppSidebar principal={principal} />
      <main className="flex-1">
        <div className="flex h-12 items-center border-b px-4">
          <SidebarTrigger />
        </div>
        <div className="px-6 py-6">{children}</div>
      </main>
    </SidebarProvider>
  );
}
```

- [ ] **Step 3: Verify**

Run: `cd $CONSOLE && npx tsc --noEmit`
Expected: clean. In the browser, the sidebar shows persona, New chat, and (once chats exist) the grouped list.

- [ ] **Step 4: Commit**

```bash
cd $CONSOLE && git add components/sidebar.tsx "app/(authed)/layout.tsx"
git commit -m "feat(ui): conversation-list sidebar via sidebar-03 block"
```

---

## Task B4: Empty-state page (`/`) — start a new chat

**Files:**
- Modify: `CONSOLE/app/(authed)/page.tsx` (replace the Ask UI with the empty state)
- Create: `CONSOLE/app/(authed)/new-chat-actions.ts`

- [ ] **Step 1: Server action to create a conversation**

Create `CONSOLE/app/(authed)/new-chat-actions.ts`:

```ts
"use server";

import { redirect } from "next/navigation";
import { backend } from "@/lib/backend";

export async function startChat(_prev: unknown, fd: FormData): Promise<{ error?: string }> {
  const text = ((fd.get("message") as string) ?? "").trim();
  if (!text) return { error: "Enter a question." };
  let id: string;
  try {
    const conv = await backend.createConversation({ first_message: text });
    id = conv.conversation_id;
  } catch {
    return { error: "Couldn't start the chat. Try again." };
  }
  redirect(`/c/${id}`);
}
```

- [ ] **Step 2: Replace the page with the empty state**

Replace `CONSOLE/app/(authed)/page.tsx`:

```tsx
"use client";

import { useActionState } from "react";
import { startChat } from "./new-chat-actions";
import { PromptBox } from "@/components/ui/chatgpt-prompt-input";

export default function HomePage() {
  const [state, formAction] = useActionState(startChat, {});
  return (
    <div className="mx-auto flex min-h-[60vh] max-w-2xl flex-col items-center justify-center gap-6">
      <h1 className="text-2xl font-semibold">How can I help you?</h1>
      <form action={formAction} className="w-full">
        <PromptBox name="message" />
        {state?.error && <p className="mt-2 text-sm text-red-600">{state.error}</p>}
      </form>
      <p className="text-xs text-muted-foreground">
        Answers are grounded only in your tenant&apos;s corpus, with citations.
      </p>
    </div>
  );
}
```

- [ ] **Step 3: Verify**

Run: `cd $CONSOLE && npx tsc --noEmit`
Expected: clean. Submitting a question creates a conversation and redirects to `/c/{id}` (next task renders it).

- [ ] **Step 4: Commit**

```bash
cd $CONSOLE && git add "app/(authed)/page.tsx" "app/(authed)/new-chat-actions.ts"
git commit -m "feat(ui): empty-state home that starts a new chat"
```

---

## Task B5: Thread view (`/c/[id]`) + send + render turns

**Files:**
- Create: `CONSOLE/app/(authed)/c/[id]/page.tsx`
- Create: `CONSOLE/app/(authed)/c/[id]/thread.tsx` (client)
- Create: `CONSOLE/app/(authed)/c/[id]/actions.ts`

- [ ] **Step 1: Server action to send a message**

Create `CONSOLE/app/(authed)/c/[id]/actions.ts`:

```ts
"use server";

import { revalidatePath } from "next/cache";
import { backend } from "@/lib/backend";
import type { ConversationMessage } from "@/lib/types";

export interface SendState {
  reply?: ConversationMessage;
  error?: string;
}

export async function sendInThread(
  conversationId: string,
  _prev: SendState,
  fd: FormData,
): Promise<SendState> {
  const text = ((fd.get("message") as string) ?? "").trim();
  if (!text) return { error: "Enter a question." };
  try {
    const reply = await backend.sendMessage(conversationId, text);
    revalidatePath(`/c/${conversationId}`);
    return { reply };
  } catch {
    return { error: "Something went wrong sending your message." };
  }
}
```

- [ ] **Step 2: Server component loads the thread**

Create `CONSOLE/app/(authed)/c/[id]/page.tsx`:

```tsx
import { notFound } from "next/navigation";
import { backend } from "@/lib/backend";
import { ApiError } from "@/lib/rag-client";
import { Thread } from "./thread";

export default async function ConversationPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  try {
    const conv = await backend.getConversation(id);
    return <Thread conversationId={id} title={conv.title} initial={conv.messages} />;
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) notFound();
    throw e;
  }
}
```

- [ ] **Step 3: Client thread with optimistic turn**

Create `CONSOLE/app/(authed)/c/[id]/thread.tsx`:

```tsx
"use client";

import { useActionState, useEffect, useRef, useState } from "react";
import { sendInThread, type SendState } from "./actions";
import { PromptBox } from "@/components/ui/chatgpt-prompt-input";
import { CitationList, ConfidenceBadge } from "@/components/citation-list";
import { Card } from "@/components/ui";
import type { ConversationMessage } from "@/lib/types";

export function Thread({
  conversationId, title, initial,
}: { conversationId: string; title: string | null; initial: ConversationMessage[] }) {
  const action = sendInThread.bind(null, conversationId);
  const [state, formAction, pending] = useActionState<SendState, FormData>(action, {});
  const [optimistic, setOptimistic] = useState<ConversationMessage[]>([]);
  const formRef = useRef<HTMLFormElement>(null);

  // Once the server revalidates, `initial` includes the new turns; clear optimistic echoes.
  useEffect(() => { setOptimistic([]); }, [initial.length]);

  const messages = [...initial, ...optimistic];

  return (
    <div className="mx-auto flex h-[calc(100vh-7rem)] max-w-3xl flex-col">
      <h1 className="mb-4 truncate text-lg font-semibold">{title ?? "New chat"}</h1>
      <div className="flex-1 space-y-4 overflow-y-auto pb-4">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="ml-auto max-w-[80%] rounded-2xl bg-primary px-4 py-2 text-sm text-primary-foreground">
              {m.content}
            </div>
          ) : (
            <Card key={i} className="max-w-[90%]">
              <div className="mb-2 flex items-center justify-between gap-2">
                <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  {m.is_fallback ? "No grounded answer" : "Answer"}
                </p>
                {!m.is_fallback && m.confidence && <ConfidenceBadge score={m.confidence} />}
              </div>
              <p className="whitespace-pre-wrap text-sm leading-relaxed">{m.content}</p>
              <CitationList citations={m.citations} />
            </Card>
          ),
        )}
        {pending && <p className="text-sm text-muted-foreground">Thinking…</p>}
      </div>

      <form
        ref={formRef}
        action={(fd) => {
          const text = String(fd.get("message") ?? "").trim();
          if (text) setOptimistic((o) => [...o, { role: "user", content: text, citations: [], confidence: null, is_fallback: false }]);
          formAction(fd);
          formRef.current?.reset();
        }}
        className="pt-2"
      >
        <PromptBox name="message" disabled={pending} />
        {state?.error && <p className="mt-2 text-sm text-red-600">{state.error}</p>}
      </form>
    </div>
  );
}
```

> Verify `ConfidenceBadge`'s prop name: open `CONSOLE/components/citation-list.tsx`. Earlier it was used as `<ConfidenceBadge score={r.confidence} />` where `r.confidence` is a `ConfidenceScore`. Pass `m.confidence` the same way; adjust the prop name if the component expects a different one.

- [ ] **Step 4: Verify end-to-end**

Run: `cd $CONSOLE && npx tsc --noEmit`
Expected: clean. In the browser: start a chat from `/`, land on `/c/{id}` with the first Q→A; ask a follow-up — the user bubble appears immediately, "Thinking…" shows, then the grounded answer with citations renders. Reload — the full thread persists.

- [ ] **Step 5: Commit**

```bash
cd $CONSOLE && git add "app/(authed)/c"
git commit -m "feat(ui): conversation thread view with optimistic send + citations"
```

---

## Task B6: Re-skin login with the login-05 block

**Files:**
- Modify: `CONSOLE/app/login/page.tsx`

- [ ] **Step 1: Re-skin the form**

Open the installed `login-05` block (under `components/` — note its path, e.g. `components/login-form.tsx`) for its markup. Rewrite `CONSOLE/app/login/page.tsx` to use that centered-card layout while preserving the existing persona switcher + `signIn` action wiring (the form still posts to the same action from `app/login/actions.ts`, using `parse-login-form.ts`). Do not change auth logic — only the surrounding markup/classes. Keep the persona `<select>`/options and the submit button; place them inside the `login-05` card structure.

- [ ] **Step 2: Verify**

Run: `cd $CONSOLE && npx tsc --noEmit && npx vitest run app/login/actions.test.ts`
Expected: clean + login action test still passes. In the browser, the login page shows the new centered card; signing in with a persona still works and lands on `/`.

- [ ] **Step 3: Commit**

```bash
cd $CONSOLE && git add app/login/page.tsx
git commit -m "feat(ui): re-skin login with login-05 block (logic unchanged)"
```

---

## Task B7: Remove dead Ask code + final verification

**Files:**
- Delete: `CONSOLE/app/(authed)/ask-actions.ts` (replaced by chat flow)
- Verify whole suite both repos

- [ ] **Step 1: Confirm `ask-actions.ts` is unreferenced**

Run: `cd $CONSOLE && grep -rn "ask-actions\|from \"./ask-actions\"\|ask(" app components lib | grep -v node_modules`
Expected: no imports remain (the old `app/(authed)/page.tsx` that imported it was replaced in B4). If anything references it, fix the reference first.

- [ ] **Step 2: Delete it**

Run: `cd $CONSOLE && git rm "app/(authed)/ask-actions.ts"`

- [ ] **Step 3: Full frontend verification**

Run: `cd $CONSOLE && npx tsc --noEmit && npx vitest run`
Expected: tsc clean, all tests pass.

- [ ] **Step 4: Full backend verification**

Run: `cd $BACKEND && ruff check src tests && mypy src && pytest -q`
Expected: all green.

- [ ] **Step 5: Commit**

```bash
cd $CONSOLE && git commit -m "chore: remove dead single-shot Ask action"
```

---

## Final manual smoke test (both servers running)

1. Backend: `cd $BACKEND && docker compose up -d postgres redis && alembic upgrade head && uvicorn rag.api.app:app --reload` (ensure `RAG_SECURITY__ALLOW_DEV_TOKEN=true` for dev token minting).
2. Frontend: `cd $CONSOLE && npm run dev`.
3. Sign in (persona) → land on `/` empty state → ask a question → redirected to `/c/{id}` with grounded answer + citation.
4. Ask an **elliptical follow-up** ("and its limits?") → confirm it resolves sensibly (condense working).
5. Reload → thread persists; sidebar lists the conversation under Today.
6. Sign in as a **different persona** → confirm the first user's conversation is **not** visible and `/c/{that-id}` 404s.

---

## Notes for the executor

- Backend `$BACKEND` and frontend `$CONSOLE` are different repos on different branches — commit in the right one. Backend commits are plain; if a subagent is dispatched per task, omit the Co-Authored-By trailer (main-session-only convention).
- Never hardcode secrets. `RAG_SECURITY__ALLOW_DEV_TOKEN` stays `false` in prod.
- If a shadcn block's exported component/prop names differ from those used above (sidebar primitives, login block path), prefer the block's actual API and adjust the import — the block is the source of truth.
