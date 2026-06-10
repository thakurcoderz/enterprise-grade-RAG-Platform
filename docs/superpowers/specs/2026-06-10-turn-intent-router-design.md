# Turn-Intent Router — Design

**Date:** 2026-06-10
**Status:** Approved
**Branch:** `feat/turn-intent-router`

## Problem

In the chat console, a conversational turn that carries no answerable question — a
greeting ("Hoola amigos"), a "thanks", or small-talk — currently flows through the full
RAG pipeline: it retrieves nothing relevant, fails the confidence gate, and returns the
"Insufficient evidence to answer reliably." fallback. That is the correct behaviour for an
unanswerable *knowledge* question but the wrong behaviour for small-talk, and it makes the
assistant feel robotic rather than conversational (ChatGPT/Claude answer a greeting with a
greeting).

## Goal

Detect whether a chat turn is **conversational** or a **knowledge** request, and answer
conversational turns with a short, friendly reply instead of declining — without weakening
the grounding guarantees for real questions.

## Scope

- **Chat console only** (`run_turn` / `run_turn_stream` in `src/rag/chat/service.py`).
- The stateless `POST /query` endpoint is **not** changed — it stays a pure RAG contract
  (always retrieves, always returns a cited answer or a fallback).
- No frontend changes required.

## Design

### Two LLM-backed units (new file `src/rag/chat/intent.py`)

Both mirror the existing `QuestionCondenser` pattern: a small class wrapping an
`LLMProvider`, one cheap call, and graceful degradation on any provider error.

**`IntentClassifier`**
- `async def classify(history, text) -> Intent` where `Intent` is an enum
  `CONVERSATIONAL | KNOWLEDGE`.
- History-aware: recent turns are included so a bare "yes" / "thanks" / "go on" is read in
  context. Classification runs on the **raw user text** (not the condensed query) — greetings
  must not be condensed.
- Constrained to a single-word output with a tiny `max_tokens`; the response is parsed
  case-insensitively, matching the `CONVERSATIONAL` keyword and treating everything else
  (including unparseable output) as `KNOWLEDGE`.
- **On any provider error → `KNOWLEDGE`** (safe default; logged `intent_classify_failed`).
  A real question is never silently dropped; the worst case is a greeting getting today's
  fallback — i.e. the pre-existing behaviour.

**`ConversationalResponder`**
- `async def respond_stream(history, text) -> AsyncIterator[str]` and a non-streaming
  `async def respond(history, text) -> str`.
- Persona: warm, concise small-talk, in the style of Claude/ChatGPT. The system prompt
  **forbids inventing corpus facts**; if the user actually asks something factual it gently
  offers to look it up rather than guessing.
- History-aware so "thanks, that helped" / "what did I just ask?" feel natural.
- **On error → a short static friendly reply**, e.g. *"Hi! I'm here to help you find
  answers in your documents — what would you like to know?"* (never a decline).

### Integration in `chat/service.py`

Both units are dependency-injected into `run_turn` / `run_turn_stream` alongside the
existing `condenser` and `pipeline`, and constructed wherever those are wired today
(the conversations route / app wiring).

`run_turn_stream` (the resume logic that computes `history` + `user_text` is unchanged):

```
classify(history, user_text)
  ├─ CONVERSATIONAL → yield StatusEvent("generating")
  │                   → for token in responder.respond_stream(history, user_text):
  │                         yield TokenEvent(token)
  │                   → yield FinalEvent(Answer(text=..., citations=[],
  │                                             confidence=None, is_fallback=False))
  │
  └─ KNOWLEDGE → standalone = condense(history, user_text)
                 → relay pipeline.answer_stream(standalone, ...)   # today's path, untouched
```

`run_turn` (non-streaming) branches identically, using `responder.respond(...)` and
returning a `TurnResult` with empty citations / `None` confidence / `is_fallback=False`.

The assistant message is persisted once after the turn completes, exactly as today
(`add_message(role="assistant", content=..., citations=[], confidence=None,
is_fallback=False)` for the conversational branch).

### Data & rendering

The conversational reply reuses the domain `Answer` with `citations=[]`,
`confidence=None`, `is_fallback=False`. The frontend already renders that as a plain
assistant message (`AnswerText`, no citation list, no confidence badge), so **no frontend
change is needed**.

### Status phase

The conversational branch emits `StatusEvent("generating")` before streaming tokens,
reusing the existing `"generating"` → "Writing the answer…" label. No new `StreamPhase` is
introduced. The frontend's optimistic `"retrieving"` label flashes for roughly the
classifier's one round-trip and then flips — acceptable, and not worth a new phase.

## Error handling

| Failure | Behaviour |
|---|---|
| Classifier LLM error | Default to `KNOWLEDGE`; log `intent_classify_failed`. Turn proceeds through RAG as today. |
| Responder LLM error | Emit a short static friendly reply; log `conversational_respond_failed`. Turn never fails. |
| Misclassification (real question → CONVERSATIONAL) | Responder prompt forbids inventing facts and offers to look it up; ambiguous/mixed turns are classified `KNOWLEDGE` by design, minimising this case. |

## Latency

The classifier adds one cheap LLM call before every chat turn. Single-word output + small
`max_tokens` keeps it minimal; for knowledge turns the frontend's optimistic status covers
the gap before the first real status event. No regex fast-path (YAGNI — keeps the
LLM-classifier decision clean and uniform).

## Testing (TDD, using `ScriptedLLM`)

- **`IntentClassifier`**: greetings / thanks / chitchat / meta ("what can you do?")
  → `CONVERSATIONAL`; real questions → `KNOWLEDGE`; ambiguous/mixed ("hi, what's our refund
  policy?") → `KNOWLEDGE`; provider error → `KNOWLEDGE`.
- **`ConversationalResponder`**: returns and streams the scripted text; provider error →
  static fallback reply.
- **`run_turn_stream`**: a conversational turn emits `TokenEvent`s followed by a
  `FinalEvent` whose `Answer` has `is_fallback=False` and empty citations, and **never
  calls retrieval**; the assistant message is persisted. A knowledge turn behaves exactly as
  today (regression guard — retrieval is invoked, citations flow through).
- **`run_turn`**: same branching for the non-streaming path.

## Out of scope / future

- Additional lanes (social vs meta split, an explicit refuse/safety lane).
- Applying the router to `/query`.
- Regex/heuristic fast-path for obvious greetings.
