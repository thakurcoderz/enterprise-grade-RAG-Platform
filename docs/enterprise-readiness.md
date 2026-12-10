# What makes this enterprise-grade

A demo RAG is ~50 lines: embed, search, stuff into a prompt. The gap between that and
something an organization can actually run is everything below. Each row states the
requirement, the mechanism, and where it lives.

## 1. Trust — answers you can verify or refuse

| Requirement | Mechanism | Code |
|---|---|---|
| Every claim is attributable | Generation is *constrained*: the model must tag claims `[Cn]` against numbered context blocks | `generation/prompts.py`, `generator.py` |
| Fabricated citations are caught | Post-generation validation maps each tag to a real chunk; flags invalid tags and uncited factual sentences | `generation/citations.py` |
| Weak evidence does not become a confident answer | A 4-factor confidence score (semantic alignment, retriever agreement, source quality, freshness) gates generation; below `confidence_threshold` the pipeline returns a fallback with guidance instead of generating | `confidence/scorer.py`, `retrieval/pipeline.py` |
| "I don't know" is a first-class outcome | Explicit `INSUFFICIENT_EVIDENCE` sentinel and fallback answers with suggestions, surfaced as `is_fallback` | `generation/fallback.py` |
| Refusal behavior is measured, not assumed | Adversarial eval dataset scores decline-vs-answer classification against a hallucination-rate target | `eval/datasets/adversarial.json`, `eval/harness.py` |

A demo hallucinates silently. This one declines, and the decline is a tested behavior.

## 2. Security and multi-tenancy

| Requirement | Mechanism | Code |
|---|---|---|
| Callers are authenticated | HMAC-signed bearer tokens, secure by default (`auth_required=true`; missing secret fails loudly rather than opening up) | `api/auth.py`, `config.py` |
| Tenants cannot see each other's data | `tenant_id` comes from the verified token, never the request body; vectors are namespaced per tenant | `api/auth.py`, `embedding/service.py:namespace_for` |
| Document-level access control | `access_policy` roles are enforced *inside the vector query* as a metadata filter — unauthorized chunks never reach the model | `retrieval/hybrid.py` |
| Write authority is separate from read authority | The `editor` role gates setting `access_policy` / `trust_score` at ingest; `admin` bypasses read filtering | `api/routes/ingest.py`, `api/auth.py` |
| Restricted documents aren't leaked by inference | `/query` returns the same fallback for "nothing indexed" and "exists but filtered"; only an admin diagnostics endpoint distinguishes them | `api/routes/admin.py`, `retrieval/pipeline.py` |
| Browser clients are explicitly allowed | CORS origins default to empty; wildcards are never combined with credentials | `config.py:CorsSettings` |

Filtering at query time rather than after retrieval is the load-bearing decision: post-filtering
leaks through result counts and wastes the `top_k` budget on documents the caller can't see.

## 3. Retrieval quality

| Requirement | Mechanism | Code |
|---|---|---|
| Exact terms *and* semantics both work | Hybrid dense + BM25 sparse in a single Pinecone query, blended by convex `dense_weight` scaling | `retrieval/hybrid.py`, `providers/sparse.py` |
| Precision at the top of the list | Cross-encoder rerank of `top_k=50` down to `rerank_top_n=8` before generation | `providers/reranker.py` |
| Chunks don't straddle meaning boundaries | Section-aware chunking at markdown headings, greedy packing to a token budget, overlapping windows for oversized sections | `chunking/semantic.py` |
| Follow-up questions retrieve correctly | History-aware condensing rewrites "and its limits?" into a standalone query before retrieval | `generation/condense.py` |
| Small talk doesn't hit the corpus | Turn-intent routing answers greetings conversationally; ambiguity and errors default to KNOWLEDGE so grounding is never weakened by a misroute | `chat/intent.py` |
| Quality is a number, not a vibe | Deterministic recall@k / precision@k / MRR / nDCG over a gold set, plus citation correctness and hallucination rate, against PRD acceptance targets (recall@10 ≥ 0.90, citation correctness ≥ 0.95, hallucination ≤ 0.02) | `eval/metrics.py`, `eval/harness.py`, `eval/run_eval.py` |

## 4. Data lifecycle and correctness over time

| Requirement | Mechanism | Code |
|---|---|---|
| Re-ingesting is safe | Content hashing plus exact dedupe (in-batch and against stored hashes); unchanged documents are no-ops | `ingestion/normalize.py`, `ingestion/dedupe.py` |
| History is auditable | Documents carry immutable versions; chunks reference `document_id` + `version_id`; provenance metadata (source, URI, author, timestamps, trust score) travels with every chunk and citation | `db/models.py`, `db/repo.py`, `domain/models.py` |
| One bad file can't poison a batch | Each source document commits in its own transaction; errors are collected into the `IngestionResult` | `ingestion/pipeline.py` |
| Postgres and the vector store stay in lockstep | Vector ids *are* chunk ids, so upserts are idempotent and reconcilable | `embedding/service.py` |
| Changing the embedding model is a supported operation | `embedding_version` is stamped on chunks and folded into cache keys; a batched, resumable re-index walks the live corpus through a new embedder | `embedding/reindex.py` |
| Caches never serve stale answers | Response keys fold in a per-tenant corpus-version counter that ingestion bumps — invalidation without key scans; embedding keys fold in the model version | `caching/keys.py`, `providers/cache.py` |
| Schema changes are versioned | Alembic migrations, autogenerated from the models | `db/migrations/` |

The cache design is the subtle one: a naive response cache is a correctness bug the day someone
ingests a corrected document. A monotonic corpus counter in the key makes every prior answer
for that tenant unreachable in O(1), with no scanning or dependency tracking.

## 5. Operations

| Requirement | Mechanism | Code |
|---|---|---|
| Requests are traceable end to end | `trace_id` per request (honors inbound `X-Trace-Id`), bound to the logging context, echoed on the response, carried on the `Answer` | `api/middleware.py`, `observability/logging.py` |
| Health is machine-checkable | `/health` liveness, `/ready` dependency readiness, `/metrics` Prometheus scrape | `api/routes/health.py` |
| RAG-specific behavior is measurable in production | Metrics for query outcome (`answered` vs `fallback`), confidence distribution, ingest counts, plus HTTP rate/latency labeled by route template to bound cardinality | `observability/metrics.py` |
| Dashboards ship with the app | Prometheus + Grafana in `docker-compose.yml`, provisioning under `ops/` | `ops/` |
| Ingestion scales independently of the API | Redis-backed job queue; the API enqueues and returns, workers drain it (`python -m rag.worker`); in-memory backend for tests | `ingestion/queue.py`, `worker.py` |
| Deployable to a cluster | Helm chart with separate API and worker Deployments, HPA, Service, Secret | `deploy/helm/rag-platform` |
| Capacity is known, not guessed | k6 load test against `/query` | `loadtest/query_load.js` |
| Configuration is environment-driven | Everything via `RAG_*` env vars through pydantic-settings; no hardcoded endpoints or credentials | `config.py` |

## 6. Engineering discipline

- **Providers behind interfaces.** `providers/base.py` defines `LLMProvider`, `EmbeddingProvider`,
  `VectorStore` (and `providers/cache.py` defines `Cache`); OpenRouter/Pinecone/Redis are
  implementations, and `providers/memory.py` gives fakes. The whole pipeline is testable with no
  network and no API keys.
- **Async throughout.** FastAPI, SQLAlchemy async, async providers — no thread-pool workarounds.
- **Typed and linted in CI.** `ruff check .`, `mypy src`, `pytest --cov` on every push and PR.
- **168 tests** covering units, API routes, streaming, auth/RBAC, caching, eval metrics, and
  ingestion — with live provider tests isolated behind a `-m live` marker so the default suite
  is hermetic.
- **Graceful degradation everywhere it matters.** A condense failure returns the raw question;
  an intent-classification failure routes to KNOWLEDGE; a missing tiktoken encoder falls back to
  whitespace counting. A support-path failure never fails the user's turn.

## What is deliberately not done

- Tracing is trace-id + structured logs. The OpenTelemetry dependencies and OTLP endpoint config
  exist, but no spans are emitted yet.
- Dedupe is exact (content hash), not near-duplicate/semantic.
- The dev-token endpoint and the local token secret must be removed/overridden before production
  — see the go-live checklist.
