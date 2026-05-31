"""Request middleware: assigns a trace id and emits per-request access logs.

Each request gets a ``trace_id`` (honoring an inbound ``X-Trace-Id`` header if present)
which is bound to the logging context and echoed back on the response. Phase 7 extends
this to full OpenTelemetry spans; the trace id established here becomes the root span id.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from ragplatform.observability.logging import get_logger, trace_id_var

_logger = get_logger("api.request")

TRACE_HEADER = "X-Trace-Id"


class TraceContextMiddleware(BaseHTTPMiddleware):
    """Bind a trace id per request and log latency/outcome."""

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

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers[TRACE_HEADER] = trace_id
        _logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            elapsed_ms=round(elapsed_ms, 2),
        )
        return response
