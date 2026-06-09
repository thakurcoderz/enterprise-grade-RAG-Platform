# Design — ChatGPT-style RAG Console (multi-turn conversations)

**Date:** 2026-06-07
**Status:** Approved (design); spec under review
**Repos:** `enterprise-grade-RAG-Platform` (Python/FastAPI backend) · `enterprise-grade-RAG-Console` (Next.js BFF frontend)

## Problem

The current frontend is single-shot Q&A: each question lands on `/`, returns one grounded
answer, and nothing is remembered. There is no way to retain prior communication or start a
new conversation. Users want a ChatGPT-like experience: a list of past conversations, a "New
chat" action, multi-turn threads where follow-up questions work naturally, and a more
polished input + sidebar + font.

## Goals

- Persistent, multi-turn **conversations** scoped per user, stored server-side.
- **History-aware** follow-ups: a follow-up like "and its limits?" is condensed against the
  thread into a standalone query before retrieval.
- Grounded answers with citations + confidence preserved per assistant turn.
- ChatGPT-style UI: conversation-list sidebar (`sidebar-03` block) + "New chat", thread view,
  the provided `PromptBox` input component, and a re-skinned login (`login-05` block).
- Font/theme cleanup (fix broken `--font-sans`, switch to Inter; keep Geist Mono).

## Non-goals (YAGNI)

- Token streaming (SSE) — **v1 is non-streaming**; streaming is a clean fast-follow.
- Image generation, web search, deep research, "think longer", voice/mic — these tools exist
  in the pasted `PromptBox` but the backend can't serve them, so they are **stripped**.
- Image upload inside chat — ingestion stays its own screen.
- Cross-user / admin visibility into others' conversations — each user sees only their own.

---

## Backend — `enterprise-grade-RAG-Platform`

The existing query pipeline (`RagPipeline.answer` in `src/rag/retrieval/pipeline.py`:
hybrid retrieve → rerank → confidence gate → constrained generate → cited `Answer`) is reused
**unchanged**. We add (1) a condense step, (2) conversation persistence, (3) chat routes.

### Data model (Alembic migration, `src/rag/db/models.py`)

Follow the existing ORM style (`Mapped`/`mapped_column`, `String` PKs, tenant scoping,
timezone-aware timestamps, JSONB for structured blobs).

`ConversationRow` — `__tablename__ = "conversations"`
- `conversation_id: str` (PK, 32-char id like other rows)
- `tenant_id: str` (indexed)
- `user_subject: str` — owner (the principal's `subject`)
- `title: str | None`
- `created_at`, `updated_at` (server defaults, `onupdate`)
- `deleted_at: datetime | None` — soft delete
- Indexes: `(tenant_id, user_subject)`; order list by `updated_at desc`.

`MessageRow` — `__tablename__ = "conversation_messages"`
- `message_id: str` (PK)
- `conversation_id: str` (FK → conversations, `ondelete="CASCADE"`)
- `seq: int` — monotonic per conversation (ordering)
- `role: str` — `"user"` | `"assistant"`
- `content: Text`
- `citations: JSONB` — serialized `list[Citation]` (assistant turns; `[]` otherwise)
- `confidence: JSONB | None` — serialized `ConfidenceScore`
- `is_fallback: bool` (default False)
- `created_at`
- Unique `(conversation_id, seq)`; index `conversation_id`.

Repositories live in `src/rag/db/repo.py` alongside the existing ones.

### RBAC

- Ownership is enforced server-side from the **verified principal** (never the body), exactly
  like `query.py`/`ingest.py`. A conversation is addressable only when
  `row.tenant_id == principal.tenant_id and row.user_subject == principal.subject`.
- A mismatch returns **404** (not 403) so existence isn't leaked across users/tenants.
- Document-level access filtering at retrieval is unchanged: each turn still passes
  `principal.access_roles` into the pipeline, so answers never surface docs the caller can't read.

### Condense step (new)

`src/rag/generation/condense.py` — `condense_question(history, question) -> str`
- Input: the last N turns (default 6, configurable) + the new user question.
- One cheap OpenRouter chat call: "Given the conversation and a follow-up, rewrite the
  follow-up as a standalone question. Return only the question." Model id configurable via
  settings (reuse the generation provider; allow a cheaper model override).
- **Short-circuit:** if there is no prior history, return the question unchanged (no LLM call).
- Failure handling: on provider error/timeout, fall back to the raw question (retrieval still
  runs) and log a warning — a condense failure must never fail the turn.

### Auto-title

`title_for(first_user_message) -> str` — first ~8 words / 60 chars trimmed on a word boundary
for v1 (no extra LLM call). Set on first turn; `PATCH` lets the user rename later.

### Endpoints (`src/rag/api/routes/conversations.py`, `tags=["conversations"]`)

All depend on `get_current_principal`; all scope by `(tenant_id, subject)`.

| Method | Path | Behavior |
|---|---|---|
| `POST` | `/conversations` | Create empty conversation (optional `first_message`: if present, runs a turn and returns conversation + messages). |
| `GET` | `/conversations` | List caller's conversations (`conversation_id`, `title`, `updated_at`), recency-sorted, excludes soft-deleted. |
| `GET` | `/conversations/{id}` | Conversation + ordered messages (404 if not owner). |
| `POST` | `/conversations/{id}/messages` | **The turn.** Persist user message → `condense_question(history, q)` → `pipeline.answer(standalone, tenant_id, access_roles, trace_id)` → persist assistant message (content/citations/confidence/is_fallback) → bump `updated_at` → return the assistant message. |
| `PATCH` | `/conversations/{id}` | Rename (`title`). |
| `DELETE` | `/conversations/{id}` | Soft delete (`deleted_at`). |

Pydantic response models mirror `QueryResponse`'s field documentation. The turn endpoint
records the same `record_query(...)` metric as `/query`.

### Backend tests (pytest)

- `condense_question`: no-history short-circuit; rewrites with history; provider-error → raw
  question fallback (mocked provider).
- Conversation CRUD + **ownership**: another subject/tenant gets 404 on get/patch/delete/turn.
- Turn endpoint: persists user+assistant rows, returns citations/confidence, honors fallback
  (mocked pipeline).
- Alembic migration upgrades/downgrades cleanly (testcontainers PG, matching existing tests).

---

## Frontend — `enterprise-grade-RAG-Console`

### BFF client (`lib/backend.ts`)

Add server-to-server methods mirroring the new endpoints:
`listConversations()`, `createConversation(firstMessage?)`, `getConversation(id)`,
`sendMessage(id, text)`, `renameConversation(id, title)`, `deleteConversation(id)`. Same
bearer-cookie + trace handling as `query`.

### Routes

- `app/(authed)/page.tsx` → **empty state**: centered "How can I help you?" + `PromptBox`.
  Submitting creates a conversation (`createConversation(firstMessage)`) then redirects to
  `/c/{id}`.
- `app/(authed)/c/[id]/page.tsx` → **thread view** (Server Component loads the conversation):
  ordered turns — user bubbles (right/neutral), assistant answers rendering the existing
  `CitationList` + `ConfidenceBadge`, fallback styling preserved. `PromptBox` pinned at the
  bottom; submit calls `sendMessage(id, text)` with an **optimistic** user turn + a "thinking…"
  assistant placeholder, then revalidates.

### Sidebar — `sidebar-03` block

Install via `npx shadcn@latest add sidebar-03` and adapt:
- Header: "RAG Console" + persona/tenant + role badges (from `principal`).
- Primary action: **"New chat"** (→ `/`).
- Body: caller's conversation list (from `listConversations()`), grouped **Today / Yesterday /
  Earlier**, each linking to `/c/{id}`, active state on current; per-item rename/delete menu.
- Footer: backend health dot (existing `/health` check), role-gated **Ingest** / **Diagnostics**
  links, **Sign out**.
- Replaces the hand-rolled `components/sidebar.tsx`; uses shadcn sidebar tokens (not hardcoded
  slate). Wrap the authed layout in `SidebarProvider` per the block.

### Input — `PromptBox`

Place at `components/ui/chatgpt-prompt-input.tsx` (the pasted component), **adapted**:
- Keep: rounded auto-growing textarea, submit/send button, disabled-when-empty.
- Remove: the tools popover (image/search/deep-research/think), mic, and image attach +
  preview/dialog — none are backend-supported. (Removing them also drops the
  `@radix-ui/react-popover`/`-dialog`/`-tooltip` needs unless reused elsewhere; install only
  what survives.)
- Wire `onSubmit` to the page's send handler (empty-state create vs. thread send).

### Login page — `login-05` block

Install via `npx shadcn@latest add login-05` and adapt the existing mock-IdP login to it:
- Keep the current behavior: persona switcher → `signIn` action mints a dev token against the
  backend and sets the session cookie (`app/login/page.tsx` + `actions.ts` +
  `parse-login-form.ts` unchanged in logic).
- Re-skin the form with the `login-05` layout (centered card, branded heading), mapping the
  persona selector + "Sign in" button into the block's structure. No new auth logic.

### Font / theme

- Fix `app/globals.css`: `--font-sans` is currently self-referential (`var(--font-sans)`), so
  body text silently falls back. Define it from the loaded font variable.
- Switch sans to **Inter** (`next/font/google`) in `app/layout.tsx`; keep **Geist Mono** for
  citations/code. Update `@theme` mappings accordingly.

### Frontend tests (Vitest)

- BFF client methods: correct path/method/body, bearer cookie forwarded, error mapping.
- Empty-state submit creates + redirects; thread submit calls `sendMessage` and renders the
  returned assistant turn (mocked backend).

---

## Data flow (one follow-up turn)

```
Browser PromptBox ──POST /c/{id} (BFF action)──▶ Next BFF ──bearer──▶ FastAPI
  POST /conversations/{id}/messages
      persist user msg
      condense(history + "and its limits?") ─▶ "limits of the refund policy"
      RagPipeline.answer(standalone, tenant, access_roles)  # hybrid→rerank→confidence→generate
      persist assistant msg (content, citations, confidence, is_fallback)
  ◀── assistant message ── BFF ── render turn (CitationList + ConfidenceBadge)
```

## Verification

- Backend: `ruff`, `mypy src`, `pytest` (incl. new condense/CRUD/ownership/turn + migration) green.
- Frontend: `tsc --noEmit`, `vitest run` green.
- E2E: sign in → "New chat" → ask → follow-up resolves via condense → answer cited; reload
  shows persisted thread; second user can't open the first user's conversation (404).

## Open items for spec review

- Confirm **Inter** as the sans font (vs. correctly-wired Geist).
- Confirm **non-streaming v1** (streaming deferred).
- Condense history window default (6 turns) and whether to use a cheaper model id.
