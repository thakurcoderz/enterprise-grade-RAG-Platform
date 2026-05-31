"""Document ingestion: load → normalize → dedupe → persist (PRD §4.1)."""

from rag.ingestion.normalize import compute_content_hash, normalize_text
from rag.ingestion.pipeline import IngestionPipeline, IngestionResult

__all__ = [
    "IngestionPipeline",
    "IngestionResult",
    "compute_content_hash",
    "normalize_text",
]
