"""In-memory source for documents supplied directly (e.g. via the API)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from rag.ingestion.sources.base import RawDocument, Source


class InlineSource(Source):
    """Yields a fixed list of already-extracted :class:`RawDocument` records."""

    def __init__(self, documents: Sequence[RawDocument]) -> None:
        self._documents = list(documents)

    async def load(self) -> AsyncIterator[RawDocument]:
        for doc in self._documents:
            yield doc
