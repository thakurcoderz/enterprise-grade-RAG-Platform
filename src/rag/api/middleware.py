"""Request middleware: assigns a trace id, emits access logs, and records metrics.

Each request gets a ``trace_id`` (honoring an inbound ``X-Trace-Id`` header if present)
which is bound to the logging context and echoed back on the response. The middleware also
records Prometheus request count + latency (labeled by the matched route template, not the
raw path, to keep cardinality bounded). The trace id is the future OpenTelemetry root span.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from rag.observability.logging import get_logger, trace_id_var
from rag.observability.metrics import http_request_duration_seconds, http_requests_total

_logger = get_logger("api.request")

TRACE_HEADER = "X-Trace-Id"


def _route_path(request: Request) -> str:
    """Matched route template (low cardinality), falling back to the raw path."""
    route = request.scope.get("route")
    return getattr(route, "path", request.url.path)


class TraceContextMiddleware(BaseHTTPMiddleware):
    """Bind a trace id per request and record latency/outcome (logs + metrics)."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        trace_id = request.headers.get(TRACE_HEADER) or uuid4().hex
        token = trace_id_var.set(trace_id)
        request.state.trace_id = trace_id
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000
            _logger.exception(
                "request_failed",
                method=request.method,
                path=request.url.path,
                elapsed_ms=round(elapsed_ms, 2),
            )
            raise
        finally:
            trace_id_var.reset(token)

        elapsed = time.perf_counter() - start
        route = _route_path(request)
        http_request_duration_seconds.labels(method=request.method, path=route).observe(elapsed)
        http_requests_total.labels(
            method=request.method, path=route, status=str(response.status_code)
        ).inc()

        response.headers[TRACE_HEADER] = trace_id
        _logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            elapsed_ms=round(elapsed * 1000, 2),
        )
        return response
