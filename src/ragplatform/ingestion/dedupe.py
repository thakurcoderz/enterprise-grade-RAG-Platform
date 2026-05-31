"""Deduplication helpers.

Exact dedup uses the normalized-content SHA-256 (see :mod:`ragplatform.ingestion.normalize`):

* **Within a batch** — :class:`ExactDeduplicator` drops byte-identical content arriving
  from multiple paths in a single run.
* **Across runs / versioning** — handled in the DB by
  :class:`ragplatform.db.repo.DocumentRepository` (same source + same hash = idempotent).

Near-duplicate detection (MinHash/SimHash over shingles) is a planned extension; the
:class:`NearDuplicateDetector` hook below documents the seam without committing to a
particular LSH backend yet.
"""

from __future__ import annotations


class ExactDeduplicator:
    """Tracks content hashes seen in the current ingestion batch."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def is_duplicate(self, content_hash: str) -> bool:
        """Return True if this hash was already seen; otherwise record and return False."""
        if content_hash in self._seen:
            return True
        self._seen.add(content_hash)
        return False

    def __len__(self) -> int:
        return len(self._seen)


class NearDuplicateDetector:
    """Placeholder for shingled MinHash/SimHash near-dup detection (future work)."""

    def __init__(self, threshold: float = 0.9) -> None:
        self.threshold = threshold

    def is_near_duplicate(self, text: str) -> bool:  # noqa: ARG002 - stub
        return False
