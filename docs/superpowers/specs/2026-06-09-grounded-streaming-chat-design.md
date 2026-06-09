# Design — Grounded Streaming Chat (ChatGPT/Claude-style)

**Date:** 2026-06-09
**Status:** Approved (design); ready for implementation plan
**Scope:** Two repos — backend (`enterprise_grade_retrieval_augmented_generation`, branch `feat/streaming-chat`) and frontend BFF (`enterprise_grade_retrieval_augmented_generation_ui`, branch `feat/streaming-chat`).

## Problem

The chat console answers in one shot and feels slow:

1. **No streaming.** OpenRouter `complete()` is a non-streaming POST; the server action awaits the *whole* reply, the UI shows "Thinking…" the entire time, then dumps the full answer at once. It doesn't feel like ChatGPT/Claude.
2. **New-chat teleport pause.** `startChat` → `createConversation({first_message})` runs the *entire* pipeline (retrieve → rerank → generate → validate) synchronously inside the create call, then the action `redirect`s. The user sits on "How can I help you?" for the full pipeline, then teleports into the thread with the answer already complete.
3. **Robotic grounding.** Every turn is treated as a cite-or-decline corpus question. Weakly/uncited answers are discarded and replaced with `Insufficient evidence to answer reliably.` — correct for a real unanswerable query, wrong and cold for borderline answers when the sources are right there to verify.

## Goals

- Live token streaming, ChatGPT/Claude feel: first words appear fast, answer types out.
- Kill the new-chat pause — the first turn streams on the thread page like any follow-up.
- **Soft grounding**: keep the answer, show its citations, and append a caveat line when support is weak/conflicting — instead of yanking the answer. Reserve the hard "Insufficient evidence" decline for genuine no-relevant-evidence retrievals only.

## Non-goals

- **Turn-intent router** (greeting/smalltalk/meta vs. corpus question — the "Hoola amigos" gap). Deferred to a separate follow-up spec; chosen approach there is an LLM classifier. Until it lands, a greeting still routes through the RAG lane.
- Response caching of streamed turns (the existing `/query` cache path is untouched; streamed conversation turns are not cached in v1).

## Key decision: soft grounding replaces hard decline

This intentionally relaxes the invariant added in backend commit `ff7674f`.

| | Today (hard decline) | New (soft grounding) |
|---|---|---|
| Weak / uncited / conflicting answer | discard → replace with `Insufficient evidence…` | **keep** the streamed answer + its citations, **append a caveat line** |
| Corrective retry on validation failure | one invisible retry, then fallback | **removed on the streaming path** (can't retry invisibly mid-stream); the caveat replaces it |
| Genuine no relevant evidence (empty/filtered retrieval) | `Insufficient evidence…` | **unchanged** — hard decline, no tokens streamed |
| Below confidence threshold | `low_confidence_answer` fallback | **unchanged** — hard decline, no tokens streamed |

Caveat copy (single line, appended after the streamed answer body):

> ⚠️ Parts of this answer may not be fully supported by your sources — please verify against the citations below.

Rationale: citations + sources are on screen, so an answer-with-caveat is more useful and far less robotic than a blanket decline, while the two hard-decline gates (no evidence, below-threshold confidence) still prevent fabrication from zero/weak context.

## Architecture

### Backend (FastAPI)

**Transport contract** — `POST /conversations/{conversation_id}/messages/stream`, returns `text/event-stream` (SSE). Owner-scoped via the same `_owned_or_404` check; cross-user access 404s exactly like the non-stream endpoints. Event types (one JSON object per SSE `data:` line):

| event | data | when |
|---|---|---|
| `status` | `{phase: "retrieving" \| "reranking" \| "generating"}` | as each pipeline phase starts |
| `token` | `{delta: string}` | each chunk of the live LLM stream (knowledge lane, grounded path) |
| `caveat` | `{text: string}` | once, after generation, if post-validation finds weak/uncited support |
| `final` | `{text, citations[], confidence, is_fallback}` | exactly once at the end; canonical persisted message |
| `error` | `{message: string}` | on failure; client shows a retry affordance |

Hard-decline turns (no evidence / below threshold) emit `status` events then a single `final` with `is_fallback:true`, **no `token` events**.

**Provider** — `src/rag/providers/openrouter.py`: add `complete_stream(...) -> AsyncIterator[str]` posting `chat/completions` with `stream: true`, parsing the OpenAI-compatible SSE delta frames (`choices[0].delta.content`). Reuses the existing retry/backoff transport for the initial connect; mid-stream errors surface as `error`. `LLMProvider` ABC (`providers/base.py`) gains the `complete_stream` method; the in-memory/scripted test doubles implement it by yielding their canned string in chunks.

**Generator** — `src/rag/generation/generator.py`: add `generate_stream(query, chunks) -> AsyncIterator[event]` that streams `complete_stream`, accumulates the full text, then runs the **existing** `validate(text, chunks)` once at the end. No corrective retry on this path. Yields token deltas, then a terminal result carrying `text`, `CitationValidation`, and a `needs_caveat` flag (`= not validation.is_valid and not is_insufficient`). The non-streaming `generate()` stays for `/query` and the non-stream message endpoint.

**Pipeline** — `src/rag/retrieval/pipeline.py`: add `answer_stream(query, ...) -> AsyncIterator[event]`:
- yield `status:retrieving` → retrieve. If empty → yield `final` `no_results_answer` (hard decline), stop.
- yield `status:reranking` → rerank → score confidence. If `< threshold` → yield `final` `low_confidence_answer` (hard decline), stop.
- yield `status:generating` → drive `generate_stream`, relaying `token` deltas. On completion build the `Answer` (`is_fallback=False`, real citations/confidence). If `needs_caveat`, append the caveat line to `answer.text` and yield a `caveat` event before `final`.
- yield `final` with the assembled `Answer`.

The existing non-streaming `answer()` / `_answer_uncached()` is unchanged (still used by `/query` and `POST …/messages`).

**Turn orchestration** — `src/rag/chat/service.py`: add `run_turn_stream(...) -> AsyncIterator[event]`. Same shape as `run_turn`: persist the **user** message, condense against history, drive `pipeline.answer_stream`, relay events, and at the end persist the **assistant** message with identical fields (`content` = final text incl. any caveat, `citations`, `confidence`, `is_fallback`). The DB commit happens after the stream completes.

**Route + create change** — `src/rag/api/routes/conversations.py`:
- New stream endpoint wraps `run_turn_stream` in a `StreamingResponse(media_type="text/event-stream")`, headers `Cache-Control: no-cache`, `X-Accel-Buffering: no`. Trace id stamped from `request.state`.
- `create_conversation`: **stop running the turn inside create.** Persist only the title + the first **user** message (new repo path or `run_turn`-style user-only insert); return immediately with the user message present and no assistant reply. The first answer is produced by the thread page opening the stream.

### BFF (Next.js)

- **SSE proxy** — `app/api/conversations/[id]/stream/route.ts` (Node runtime, `POST`): read `{text}` from the body, attach the `rag_session` bearer via `requireToken()`, open the upstream FastAPI stream server-to-server, and pipe the upstream `ReadableStream` straight to the browser response with `Content-Type: text/event-stream`. No buffering.
- **`lib/backend.ts`** — `createConversation` no longer carries `first_message` semantics that run a turn (the backend create now persists only the user message). Keep `sendMessage` (one-shot) available as a non-streaming fallback but it's no longer the primary path.

### Frontend (UI)

- **`useStreamingTurn` hook** (new client hook): `POST`s to the BFF stream route, parses the SSE event stream with a `ReadableStream` reader + a small line buffer, and exposes `{ phase, draftText, caveat, citations, confidence, isFallback, done, error, start() }`. Accumulates `token` deltas into `draftText`; on `final`, sets canonical citations/confidence/isFallback.
- **`thread.tsx`**: replace the `useActionState` server-action send with `useStreamingTurn`. Keep the optimistic user echo. Render the in-flight assistant bubble progressively from `draftText` (with a blinking cursor), show the `phase` status line before the first token ("Searching your sources…" for retrieving/reranking). On `final`, attach citations/confidence, render the caveat line (if any) in the existing amber style, then `revalidatePath` to reconcile with canonical server state. Genuine `is_fallback` (no citations, no draft) still renders the amber "Insufficient evidence" guidance.
- **Home page** — `app/(authed)/page.tsx` + `new-chat-actions.ts`: `startChat` calls `createConversation` (persists the user message only) then `redirect(/c/{id})`. `thread.tsx` detects a **trailing unanswered user message** (last message `role==="user"`) and auto-calls `start()` once on mount — so the first turn streams identically to a follow-up, with no teleport pause.

## Data flow (one turn)

```
user submits
  → optimistic user echo
  → POST /api/conversations/{id}/stream  (BFF)
  → FastAPI SSE:
      status:retrieving → status:reranking → status:generating
      grounded:        token,token,… [+ caveat] → final{citations,confidence,is_fallback:false}
      no-evidence/low-confidence: (no tokens) → final{is_fallback:true, text=Insufficient…}
  → client commits final → revalidatePath → canonical state matches
```

New chat is the same flow, kicked off by the thread page auto-detecting the trailing unanswered user message after the immediate redirect.

## Error handling

- **Mid-stream LLM failure:** emit `error`; client keeps any partial `draftText`, shows a "couldn't finish — retry" affordance; no assistant message is persisted (so a retry re-runs cleanly).
- **Connection drop (client):** the optimistic echo remains; on navigation/refresh the canonical server state (user message persisted, no assistant reply) lets the thread auto-retry the trailing user message.
- **Auth/ownership:** stream endpoint 404s for non-owners before any work, same as the other conversation routes.
- **No assistant persistence until `final`** — partial streams never leave a half-written assistant row.

## Testing

**Backend**
- `generate_stream`: yields token deltas then a terminal result; `needs_caveat` true iff validation fails and not the insufficient sentinel; non-streaming `generate()` behavior unchanged.
- `answer_stream`: correct phase order; grounded turn streams tokens → `caveat?` → `final` with real citations; **no-evidence and below-threshold turns stream zero token events** and a `final` `is_fallback:true`; caveat appended to `answer.text` when support is weak.
- `run_turn_stream`: persists user then assistant message with identical fields to `run_turn`; assistant `content` includes the caveat line when present; commit happens once at end.
- Route: stream endpoint returns `text/event-stream`; cross-user access 404s; `create_conversation` persists only the user message (no assistant reply) and no longer runs the pipeline.
- Scripted/in-memory `LLMProvider` doubles implement `complete_stream` by chunking their canned response.

**Frontend**
- `useStreamingTurn` parses a multi-event SSE body (status/token/caveat/final) and accumulates `draftText`.
- Grounded render shows progressive text + cursor, then citations/confidence + caveat line.
- `is_fallback` render shows amber guidance, no draft, no sources.
- Trailing-unanswered-user auto-start fires exactly once on mount.

## Verification

- Backend: `ruff check`, `mypy src`, `pytest` green.
- Frontend: `tsc --noEmit`, `vitest` green; manual: new chat shows the user bubble + status instantly then streams (no teleport); a borderline answer streams with the caveat + citations; an out-of-corpus question hard-declines with no tokens.

## File touch list

**Backend**
- `src/rag/providers/base.py` — `complete_stream` on `LLMProvider`
- `src/rag/providers/openrouter.py` — streaming POST + SSE delta parse
- `src/rag/providers/memory.py` / `tests/helpers.py` — `complete_stream` on doubles
- `src/rag/generation/generator.py` — `generate_stream`
- `src/rag/retrieval/pipeline.py` — `answer_stream`
- `src/rag/chat/service.py` — `run_turn_stream`
- `src/rag/api/routes/conversations.py` — stream endpoint + create change
- `tests/test_rag_pipeline.py`, `tests/test_chat_service.py`, `tests/test_conversations_api.py` — streaming + create coverage

**Frontend**
- `app/api/conversations/[id]/stream/route.ts` — SSE proxy (new)
- `hooks/use-streaming-turn.ts` — streaming hook (new)
- `app/(authed)/c/[id]/thread.tsx` — streaming render + auto-start
- `app/(authed)/page.tsx` / `app/(authed)/new-chat-actions.ts` — immediate redirect
- `lib/backend.ts` — create persists user message only
