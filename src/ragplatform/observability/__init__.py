"""Observability: structured logging now; tracing + metrics added in Phase 7."""

from ragplatform.observability.logging import configure_logging, get_logger

__all__ = ["configure_logging", "get_logger"]
