"""Document ingestion: load → normalize → dedupe → persist (PRD §4.1)."""

from ragplatform.ingestion.normalize import compute_content_hash, normalize_text
from ragplatform.ingestion.pipeline import IngestionPipeline, IngestionResult

__all__ = [
    "IngestionPipeline",
    "IngestionResult",
    "compute_content_hash",
    "normalize_text",
]
