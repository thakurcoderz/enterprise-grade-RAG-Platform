# Enterprise-Grade RAG Platform

Production retrieval-augmented generation: citation-grounded answers over enterprise
document corpora, with hybrid retrieval, reranking, confidence scoring, constrained
generation, evaluation, observability, and RBAC.

See [`docs/`](docs) for the
[architecture](docs/architecture.md) and [what makes this enterprise-grade](docs/enterprise-readiness.md).

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI (async) |
| Generation + embeddings | OpenRouter (OpenAI-compatible) |
| Vector store | Pinecone (sparse-dense hybrid) |
| Metadata / provenance | PostgreSQL + SQLAlchemy + Alembic |
| Cache | Redis |
| Observability | OpenTelemetry → Prometheus / Grafana |
| Eval | ragas + custom harness |

## Local development

Requires Python 3.12 and Docker.

```bash
# 1. Create and activate the project-local virtualenv
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install the package with dev + all extras
pip install -e ".[dev,data,retrieval,cache,observability,eval]"

# 3. Configure environment
cp .env.example .env   # then fill in OpenRouter + Pinecone keys

# 4. Start backing services + app
docker compose up --build

# 5. Verify
curl localhost:8000/health
```

### Run the API without Docker

```bash
source .venv/bin/activate
uvicorn rag.api.app:app --reload
```

### Database migrations (Alembic)

```bash
source .venv/bin/activate
export RAG_POSTGRES__DSN="postgresql+asyncpg://rag:rag@localhost:5432/rag"
alembic upgrade head                          # apply migrations
alembic revision --autogenerate -m "message"  # generate after model changes
```

### Authentication & access control

All `/ingest*`, `/query`, `/conversations*`, and `/admin/*` routes require a **bearer token** (HMAC-signed).
Send it as `Authorization: Bearer <token>`; in Swagger (`/docs`) click **Authorize** and
paste the token. The token carries the caller's `tenant_id` and `roles` — these come from
the token, never the request body, so a caller can only ever touch its own tenant.

There are **two distinct role concepts** (the common source of confusion):

| Concept | What it controls |
|---|---|
| `editor` role (on the token) | Permission to **set** `access_policy` / `trust_score` when *ingesting*. |
| `access_policy` (on a document) | Which roles may later **retrieve** that document. Empty = public within the tenant. Non-empty restricts reads to tokens whose roles intersect the list. |
| `is_admin` (on the token) | Bypasses document-level access filtering entirely. |

> Pitfall: ingesting a doc with `access_policy: ["eng"]` while your *query* token only has
> role `editor` means you cannot read your own document — `editor` lets you *set* the policy,
> but you must also carry the `eng` role (or be admin) to *read* it. Leave `access_policy`
> empty to make a document public within the tenant.

**Getting a token (local dev).** Set `RAG_SECURITY__ALLOW_DEV_TOKEN=true` and call:

```bash
curl -s localhost:8000/auth/dev-token \
  -H 'Content-Type: application/json' \
  -d '{"subject":"me","tenant_id":"demo","roles":["editor","eng"]}'
# -> {"access_token":"...","token_type":"bearer","expires_in":3600}
```

This endpoint is **disabled (403) by default** and must stay off in production, where tokens
come from your identity provider instead.

**Diagnosing empty results.** `/query` intentionally returns the same "insufficient evidence"
fallback whether nothing is indexed *or* matching documents exist but your roles can't read
them (it won't leak the existence of restricted docs). To tell the two apart, an **admin**
token can call `POST /admin/retrieval-diagnostics`, which reports `total_in_tenant` vs
`visible` vs `blocked` and names the blocking `access_policy` values.

**Browser front ends (CORS).** Set the allowed origins, e.g.
`RAG_CORS__ALLOW_ORIGINS='["http://localhost:3000"]'`. Empty (default) = no cross-origin access.

### Quality gates

```bash
source .venv/bin/activate
ruff check .
mypy src
pytest          # integration tests auto-detect the Docker socket; skip if unavailable
```

## API reference (building a front end)

The backend is a plain JSON + SSE API, so any front end (web, mobile, CLI) can sit on top of it.
Interactive docs are served at **`/docs`** (Swagger UI) and the machine-readable schema at
**`/openapi.json`**: generate a typed client from it rather than hand-writing types.

Every route except `/health`, `/ready`, `/metrics` and `/auth/dev-token` needs
`Authorization: Bearer <token>`. Tenant and roles always come from the token. For a browser
app, allow its origin with `RAG_CORS__ALLOW_ORIGINS` (see above), or keep the token on your own
server and call the API server to server (Backend-for-Frontend), which keeps the token out of
the browser.

| Method | Path | Auth | Body → response |
|---|---|---|---|
| POST | `/auth/dev-token` | none (dev only) | `{subject, tenant_id, roles[], is_admin}` → `{access_token, token_type, expires_in}` |
| POST | `/query` | token | `{query}` → `{answer, citations[], is_fallback, confidence, suggestions[], trace_id}` |
| POST | `/conversations` | token | `{first_message?}` → `{conversation_id, title, messages[]}` |
| GET | `/conversations` | token | → `{conversations: [{conversation_id, title, updated_at}]}` (caller's own only) |
| GET | `/conversations/{id}` | token | → `{conversation_id, title, messages[]}` |
| PATCH | `/conversations/{id}` | token | `{title}` → 204 |
| DELETE | `/conversations/{id}` | token | → 204 |
| POST | `/conversations/{id}/messages` | token | `{text}` → one message (no streaming) |
| POST | `/conversations/{id}/messages/stream` | token | `{text}` → `text/event-stream` (below) |
| POST | `/ingest` | token | `{documents: [{text, source_uri, title?, author?, trust_score?, access_policy[]?}]}` |
| POST | `/ingest/file` | token | multipart: `files` (PDF/DOCX/PPTX/XLSX/HTML/MD/TXT), `trust_score?`, `access_policy?` (repeat field) |
| POST | `/ingest/url` | token | `{urls[], trust_score?, access_policy[]?}`; private/loopback hosts rejected |
| POST | `/admin/retrieval-diagnostics` | admin token | `{query, simulate_roles?}` → `{total_in_tenant, visible, blocked, blocking_policies[], blocked_sources[]}` |
| GET | `/health` · `/ready` · `/metrics` | none | liveness · dependency readiness · Prometheus |

All three ingest routes return `{created, new_versions, unchanged, batch_duplicates,
chunks_written, errors[]}`. Setting `access_policy` or `trust_score` needs the `editor` role.

**Shapes worth knowing.** A message is `{message_id, role, content, citations[], confidence,
is_fallback, created_at}`. A citation is `{chunk_id, document_id, source_uri, label, quote}`;
render `label` as the footnote and link `source_uri`. `confidence` is `{value, freshness,
source_quality, retriever_agreement, semantic_alignment}`, each 0 to 1. When `is_fallback` is
true the system declined to answer for lack of evidence: show `answer` plus `suggestions`, not
an error.

**Streaming a chat turn.** `/conversations/{id}/messages/stream` sends Server-Sent Events in
this order:

```text
event: status   data: {"phase": "retrieving" | "reranking" | "generating"}   (zero or more)
event: token    data: {"delta": "..."}                                        (zero or more; append)
event: final    data: {"text", "citations", "confidence", "is_fallback"}       (exactly one)
event: error    data: {"message": "..."}                                      (instead of final, on failure)
```

Treat `final.text` as the canonical answer: it replaces the streamed tokens, because a
fallback answer arrives with no tokens at all. It is a `POST`, so use `fetch` and read the
body rather than `EventSource`:

```ts
const res = await fetch(`${API}/conversations/${id}/messages/stream`, {
  method: "POST",
  headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
  body: JSON.stringify({ text }),
});
const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
let buf = "";
for (;;) {
  const { value, done } = await reader.read();
  if (done) break;
  buf += value;
  let i;
  while ((i = buf.indexOf("\n\n")) >= 0) {
    const frame = buf.slice(0, i); buf = buf.slice(i + 2);
    const event = frame.match(/^event: (.*)$/m)?.[1];
    const data = JSON.parse(frame.match(/^data: (.*)$/m)?.[1] ?? "{}");
    // event: "status" | "token" | "final" | "error"
  }
}
```

**Errors.** `401` missing or invalid token, `403` missing role (editor or admin), `404`
conversation not found or not yours, `422` validation (FastAPI's `detail` array). Every
response carries an `X-Trace-Id` header; quote it when reporting a problem.

## Project layout

```
src/rag/
  config.py        # env-driven settings (pydantic-settings)
  domain/          # core models: Document, Chunk, Citation, ConfidenceScore, Answer
  providers/       # OpenRouter, Pinecone, sparse encoder, reranker, cache (later phases)
  ingestion/       # source loaders + normalize/extract/dedupe pipeline (Phase 1)
  chunking/        # semantic chunking (Phase 2)
  embedding/       # batched embedding service (Phase 2)
  retrieval/       # hybrid retrieval + orchestration (Phase 3)
  confidence/      # confidence scoring engine (Phase 4)
  generation/      # constrained generation + citation enforcement (Phase 3-4)
  api/             # FastAPI app, routes, middleware, auth
  observability/   # logging now; tracing + metrics (Phase 7)
eval/              # evaluation datasets + harness (Phase 6)
tests/             # unit + integration (testcontainers)
```
