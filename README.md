# Enterprise-Grade RAG Platform

Production retrieval-augmented generation: citation-grounded answers over enterprise
document corpora, with hybrid retrieval, reranking, confidence scoring, constrained
generation, evaluation, observability, and RBAC.

See the full delivery plan at
`~/.claude/plans/prd-enterprise-grade-whimsical-valley.md`.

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
uvicorn ragplatform.api.app:app --reload
```

### Database migrations (Alembic)

```bash
source .venv/bin/activate
export RAG_POSTGRES__DSN="postgresql+asyncpg://rag:rag@localhost:5432/rag"
alembic upgrade head                          # apply migrations
alembic revision --autogenerate -m "message"  # generate after model changes
```

### Quality gates

```bash
source .venv/bin/activate
ruff check .
mypy src
pytest          # integration tests auto-detect the Docker socket; skip if unavailable
```

## Project layout

```
src/ragplatform/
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
