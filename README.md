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

All `/ingest*`, `/query`, and `/admin/*` routes require a **bearer token** (HMAC-signed).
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
