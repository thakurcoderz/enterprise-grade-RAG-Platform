"""Filesystem source backed by Microsoft ``markitdown``.

``markitdown`` converts PDF, DOCX, PPTX, XLSX, HTML and more to clean markdown with a
single API, so one loader covers most enterprise file formats. Plaintext/markdown files
take a direct-read fast path (no markitdown overhead). Conversion is synchronous, so it
runs in a worker thread to keep the async generator non-blocking.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable, Sequence
from pathlib import Path

from ragplatform.domain.models import SourceType
from ragplatform.ingestion.sources.base import RawDocument
from ragplatform.observability.logging import get_logger

_logger = get_logger("ingestion.files")

# Extensions read directly as UTF-8 text (markitdown not needed).
_PLAINTEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".log"}
# Extensions routed through markitdown for extraction.
_MARKITDOWN_EXTS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls",
    ".html", ".htm", ".csv", ".json", ".xml", ".epub",
}
_SUPPORTED_EXTS = _PLAINTEXT_EXTS | _MARKITDOWN_EXTS


def _infer_source(ext: str) -> SourceType:
    if ext == ".pdf":
        return SourceType.PDF
    if ext in {".html", ".htm"}:
        return SourceType.WEB
    return SourceType.PLAINTEXT


class FileSource:
    """Load documents from files or directories.

    Args:
        paths: Files and/or directories to ingest. Directories are walked recursively.
        source: Override the inferred :class:`SourceType` for every document.
        trust_score / access_policy / tenant_id: Provenance defaults applied to all docs.
    """

    def __init__(
        self,
        paths: str | Path | Iterable[str | Path],
        *,
        source: SourceType | None = None,
        trust_score: float = 0.5,
        access_policy: Sequence[str] | None = None,
        tenant_id: str = "default",
    ) -> None:
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self._paths = [Path(p) for p in paths]
        self._source_override = source
        self._trust_score = trust_score
        self._access_policy = list(access_policy or [])
        self._tenant_id = tenant_id

    def _iter_files(self) -> Iterable[Path]:
        for root in self._paths:
            if root.is_dir():
                for path in sorted(root.rglob("*")):
                    if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTS:
                        yield path
            elif root.is_file():
                yield root
            else:
                _logger.warning("path_not_found", path=str(root))

    async def load(self) -> AsyncIterator[RawDocument]:
        for path in self._iter_files():
            ext = path.suffix.lower()
            try:
                text = await self._extract(path, ext)
            except Exception as exc:  # noqa: BLE001 - skip unreadable files, keep ingesting
                _logger.warning("extract_failed", path=str(path), error=str(exc))
                continue
            if not text.strip():
                _logger.warning("empty_document", path=str(path))
                continue
            yield RawDocument(
                text=text,
                source=self._source_override or _infer_source(ext),
                source_uri=str(path.resolve()),
                title=path.stem,
                trust_score=self._trust_score,
                access_policy=list(self._access_policy),
                tenant_id=self._tenant_id,
                extra={"filename": path.name, "ext": ext},
            )

    async def _extract(self, path: Path, ext: str) -> str:
        if ext in _PLAINTEXT_EXTS:
            return await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
        return await asyncio.to_thread(self._markitdown_convert, path)

    @staticmethod
    def _markitdown_convert(path: Path) -> str:
        # Imported lazily so the plaintext path (and unit tests) don't require markitdown.
        from markitdown import MarkItDown

        result = MarkItDown().convert(str(path))
        return result.text_content or ""
