"""Source abstraction.

A :class:`Source` yields :class:`RawDocument` records — extracted text plus provenance
metadata — which the pipeline normalizes, dedupes, and persists. Concrete sources (files,
wikis, databases, APIs, cloud storage, web) implement :meth:`Source.load`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from ragplatform.domain.models import SourceType


@dataclass(slots=True)
class RawDocument:
    """Extracted text and provenance for a single source document, pre-normalization."""

    text: str
    source: SourceType
    source_uri: str
    title: str | None = None
    author: str | None = None
    trust_score: float = 0.5
    access_policy: list[str] = field(default_factory=list)
    tenant_id: str = "default"
    extra: dict[str, str] = field(default_factory=dict)


class Source(ABC):
    """Base class for document sources."""

    @abstractmethod
    def load(self) -> AsyncIterator[RawDocument]:
        """Yield raw documents from this source.

        Implementations are async generators so large/streaming sources never need to
        materialize the full corpus in memory.
        """
        raise NotImplementedError
