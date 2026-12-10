# Architecture — what is built

The platform answers questions over an enterprise document corpus with **citation-grounded**
answers, and refuses to answer when the evidence is weak. Everything below is implemented
and covered by the test suite (168 test functions in `tests/`).

## Two flows

```
INGEST                                    QUERY
  source (files / url / inline)             question
    ↓ load                                    ↓ condense (chat only, history-aware)
  normalize + content hash                    ↓ intent route (chat only)
    ↓ dedupe (exact, in-batch + by hash)    hybrid retrieve (dense + BM25, access-filtered)
  persist Document + immutable Version        ↓ rerank (cross-encoder, top_n)
    ↓ chunk (section-aware, token windows)  confidence score (4 factors)
  embed (batched) + sparse encode             ↓ gate: below threshold → fallback answer
    ↓ upsert vectors (tenant namespace)     constrained generate (must cite [Cn])
  persist Chunk rows (embedding_version)      ↓ validate citations against real chunks
    ↓ bump tenant corpus version            Answer{text, citations, confidence, trace_id}
```

## Module map

| Package | Responsibility |
|---|---|
| `rag/config.py` | All settings from env (`RAG_*`, `__` for nesting), validated once, injected via `get_settings()` |
| `rag/domain/models.py` | `Document`, `Chunk`, `RetrievedChunk`, `ConfidenceScore`, `Citation`, `Answer` |
| `rag/ingestion/` | `sources/` (files, url, inline) → `normalize` → `dedupe` → `pipeline` (per-document transaction); `queue.py` for async ingest |
| `rag/chunking/semantic.py` | Split at markdown headings, greedily pack sections to a token budget, overlap-window anything oversized; `tiktoken` with a whitespace fallback |
| `rag/embedding/` | `service.py` chunk→embed→upsert (vector id == chunk id); `reindex.py` embedding-version migration |
| `rag/retrieval/` | `hybrid.py` single Pinecone query with dense + sparse vectors blended by `dense_weight`; `pipeline.py` end-to-end orchestration; `stream.py` SSE event types |
| `rag/confidence/scorer.py` | Weighted blend of semantic alignment (0.40), source quality (0.25), retriever agreement (0.20), freshness (0.15) |
| `rag/generation/` | `prompts.py` constrained prompt, `generator.py` (sync + streaming), `citations.py` tag parsing/validation, `fallback.py` decline answers, `condense.py` follow-up rewriting |
| `rag/chat/` | `service.py` multi-turn orchestration over the same pipeline; `intent.py` conversational-vs-knowledge routing |
| `rag/providers/` | `openrouter.py` (chat + embeddings), `pinecone_store.py`, `sparse.py` (BM25), `reranker.py`, `cache.py` (Redis + in-memory), `memory.py` fakes for tests — all behind the `base.py` protocols |
| `rag/db/` | SQLAlchemy models, `repo.py` documents/versions/chunks, `conversation_repo.py`, Alembic migrations |
| `rag/api/` | FastAPI app, bearer-token auth + RBAC, trace-id/metrics middleware, routes |
| `rag/observability/` | Structured logging with trace-id context, Prometheus registry + metrics |
| `rag/worker.py` | `python -m rag.worker` — drains the ingest queue |
| `eval/` | Deterministic ranking metrics, gold + adversarial datasets, harness with PRD acceptance targets |

## Request lifecycle

1. **Middleware** assigns a `trace_id` (honors inbound `X-Trace-Id`), binds it to the logging
   context, echoes it back, and records request count + latency labeled by *route template*
   (bounded cardinality) — `api/middleware.py`.
2. **Auth** verifies the HMAC bearer token and yields a principal carrying `tenant_id` and
   `roles`. Tenant is never read from the request body — `api/auth.py`.
3. **Route** resolves dependencies from `bootstrap.py` (providers wired once per app).
4. **Pipeline** runs retrieve → rerank → score → gate → generate → validate citations.
5. **Response** carries the answer, its citations, the confidence breakdown, and the trace id.

## API surface

| Method | Path | Notes |
|---|---|---|
| POST | `/query` | Stateless one-shot RAG query |
| POST | `/ingest`, `/ingest/file`, `/ingest/url` | Editor role required to set `access_policy` / `trust_score` |
| POST | `/conversations` · GET `/conversations` · GET/DELETE `/conversations/{id}` | Chat console CRUD |
| POST | `/conversations/{id}/messages` | Non-streaming turn |
| POST | `/conversations/{id}/messages/stream` | SSE: status → token deltas → final answer with citations |
| POST | `/admin/retrieval-diagnostics` | Admin-only: `total_in_tenant` vs `visible` vs `blocked` |
| POST | `/auth/dev-token` | Local dev only, 403 unless explicitly enabled |
| GET | `/health` · `/ready` · `/metrics` | Liveness, dependency readiness, Prometheus scrape |

## Runtime topology

`docker-compose.yml` runs Postgres 16, Redis 7, the API, Prometheus, and Grafana.
`deploy/helm/rag-platform` deploys the API and worker as separate Deployments with an HPA,
a Service, and a Secret. `loadtest/query_load.js` is a k6 script for `/query`.
CI (`.github/workflows/ci.yml`) runs `ruff`, `mypy src`, and `pytest --cov` on every PR.
