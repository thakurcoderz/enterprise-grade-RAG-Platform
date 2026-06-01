# Deployment

Production deployment artifacts for the RAG platform (Phase 8).

## Components

The platform runs as two horizontally-scalable workloads sharing Postgres, Redis, and
Pinecone:

- **API** (`uvicorn rag.api.app:app`) — serves `/query`, `/ingest`, `/health`, `/ready`,
  `/metrics`. The `/ingest` route can enqueue work onto the Redis queue for async processing.
- **Worker** (`python -m rag.worker`) — drains the Redis ingestion queue and runs the
  embed + upsert pipeline. Scale replicas to increase ingestion throughput.

## Helm

```bash
helm install rag deploy/helm/rag-platform \
  --set image.repository=<registry>/rag-platform \
  --set image.tag=<version> \
  --set secrets.openrouterApiKey=$RAG_OPENROUTER__API_KEY \
  --set secrets.pineconeApiKey=$RAG_PINECONE__API_KEY \
  --set secrets.securityTokenSecret=$RAG_SECURITY__TOKEN_SECRET
```

Both deployments ship with HorizontalPodAutoscalers (CPU-based). In real clusters, inject
secrets from an external manager (External Secrets / Vault) rather than `--set`.

## Embedding-version migration

Changing the embedding model invalidates existing vectors. Run a re-index
(`rag.embedding.reindex.ReindexService`) against the new model — point it at a fresh
index/namespace for dimensionality changes and cut traffic over once complete.

## Load testing

```bash
BASE_URL=https://rag.example.com TOKEN=<bearer> k6 run loadtest/query_load.js
```

Thresholds encode the PRD targets (P95 end-to-end < 3s, error rate < 1%).
