"""Prometheus metrics (PRD §4.12).

A dedicated :class:`CollectorRegistry` (rather than the global default) keeps metrics
isolated and avoids duplicate-registration errors when multiple app instances are built in
the same process (e.g. tests). The API middleware records request counts + latency; the
query/ingest routes record RAG-specific outcomes. Scrape via ``GET /metrics``.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

http_requests_total = Counter(
    "rag_http_requests_total",
    "Total HTTP requests.",
    ["method", "path", "status"],
    registry=REGISTRY,
)
http_request_duration_seconds = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "path"],
    registry=REGISTRY,
)
rag_queries_total = Counter(
    "rag_queries_total",
    "RAG query outcomes.",
    ["outcome"],  # "answered" | "fallback"
    registry=REGISTRY,
)
rag_query_confidence = Histogram(
    "rag_query_confidence",
    "Confidence score of RAG answers.",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    registry=REGISTRY,
)
rag_ingest_documents_total = Counter(
    "rag_ingest_documents_total",
    "Documents processed by ingestion, by outcome.",
    ["status"],  # "created" | "new_version" | "unchanged" | "batch_duplicate" | "error"
    registry=REGISTRY,
)


def record_query(*, is_fallback: bool, confidence: float | None) -> None:
    rag_queries_total.labels(outcome="fallback" if is_fallback else "answered").inc()
    if confidence is not None:
        rag_query_confidence.observe(confidence)


def render_latest() -> tuple[bytes, str]:
    """Serialize the registry for the scrape endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
