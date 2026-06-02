"""Ingestion endpoints — three ways to submit documents:

* ``POST /ingest``       — inline, already-extracted text (JSON).
* ``POST /ingest/file``  — upload raw files (PDF/DOCX/PPTX/XLSX/HTML/MD/...); the server
  extracts text with Microsoft markitdown. **Preferred** for real documents.
* ``POST /ingest/url``   — fetch + extract a remote document (SSRF-guarded).

All three bind ``tenant_id`` to the authenticated principal (the client cannot set it),
preventing cross-tenant corpus poisoning. Setting ``access_policy`` or a non-default
``trust_score`` requires the editor role. See :mod:`rag.api.auth`.
"""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from rag.api.auth import Principal, get_current_principal, is_editor
from rag.api.deps import get_ingestion_pipeline
from rag.config import SecuritySettings
from rag.domain.models import SourceType
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.sources import InlineSource
from rag.ingestion.sources.base import RawDocument
from rag.ingestion.sources.files import extract_file, infer_source, is_supported
from rag.ingestion.sources.web import UnsafeUrlError, fetch_url
from rag.observability.logging import get_logger
from rag.observability.metrics import rag_ingest_documents_total

router = APIRouter(tags=["ingest"])
_logger = get_logger("api.ingest")

_DEFAULT_TRUST = 0.5

# Map content-types to a suffix so markitdown selects the right converter for fetched bytes.
_CONTENT_TYPE_SUFFIX = {
    "application/pdf": ".pdf",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "application/json": ".json",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}


# Reused field docs so all three ingest endpoints describe access control identically.
_ACCESS_POLICY_DESC = (
    "Access groups allowed to RETRIEVE this document. Empty = public (any caller in the "
    "tenant can read it). Non-empty restricts reads to callers whose token roles intersect "
    "this list — e.g. ['eng'] hides the doc from everyone except eng-role tokens (and "
    "admins). Setting this requires the editor role."
)
_TRUST_SCORE_DESC = (
    "Source trustworthiness in [0,1]; feeds the retrieval confidence score (higher = more "
    "trusted). Defaults to 0.5. Setting a non-default value requires the editor role."
)


class InlineDocument(BaseModel):
    text: str = Field(min_length=1, description="Already-extracted document text to index.")
    source_uri: str = Field(
        description="Provenance identifier shown in citations (URL, file path, or any "
        "stable id).",
        examples=["s3://docs/runbooks/checkout.md"],
    )
    title: str | None = Field(default=None, description="Optional human-readable title.")
    author: str | None = Field(default=None, description="Optional author/owner.")
    source: SourceType = Field(
        default=SourceType.PLAINTEXT, description="Origin type of the document."
    )
    trust_score: float = Field(
        default=_DEFAULT_TRUST, ge=0.0, le=1.0, description=_TRUST_SCORE_DESC
    )
    access_policy: list[str] = Field(default_factory=list, description=_ACCESS_POLICY_DESC)


class IngestRequest(BaseModel):
    documents: list[InlineDocument] = Field(
        min_length=1, description="One or more already-extracted documents to index."
    )


class UrlIngestRequest(BaseModel):
    urls: list[str] = Field(
        min_length=1,
        description="Public http(s) URLs to fetch and extract. Private/loopback/"
        "link-local hosts are rejected (SSRF guard).",
        examples=[["https://example.com/whitepaper.pdf"]],
    )
    trust_score: float = Field(
        default=_DEFAULT_TRUST, ge=0.0, le=1.0, description=_TRUST_SCORE_DESC
    )
    access_policy: list[str] = Field(default_factory=list, description=_ACCESS_POLICY_DESC)


class IngestResponse(BaseModel):
    created: int = Field(description="New documents indexed for the first time.")
    new_versions: int = Field(
        description="Documents re-indexed as a new version (content changed)."
    )
    unchanged: int = Field(
        description="Documents skipped because content was identical (dedupe)."
    )
    batch_duplicates: int = Field(description="Duplicates within this request, indexed once.")
    chunks_written: int = Field(
        description="Total chunks embedded and upserted to the vector store."
    )
    errors: list[str] = Field(description="Per-document extraction/processing errors, if any.")


def _enforce_editor(
    security: SecuritySettings,
    principal: Principal,
    *,
    access_policy: Sequence[str],
    trust_score: float,
) -> None:
    """Non-editors may only ingest private, default-trust documents into their tenant."""
    if not is_editor(principal, security) and (access_policy or trust_score != _DEFAULT_TRUST):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="setting access_policy or trust_score requires the editor role",
        )


async def _ingest(
    pipeline: IngestionPipeline, raw: list[RawDocument], *, extra_errors: list[str] | None = None
) -> IngestResponse:
    result = await pipeline.ingest(InlineSource(raw)) if raw else None
    created = result.created if result else 0
    new_versions = result.new_versions if result else 0
    unchanged = result.unchanged if result else 0
    batch_duplicates = result.batch_duplicates if result else 0
    chunks = result.chunks_written if result else 0
    errors = list(result.errors) if result else []
    errors.extend(extra_errors or [])

    rag_ingest_documents_total.labels(status="created").inc(created)
    rag_ingest_documents_total.labels(status="new_version").inc(new_versions)
    rag_ingest_documents_total.labels(status="unchanged").inc(unchanged)
    rag_ingest_documents_total.labels(status="batch_duplicate").inc(batch_duplicates)
    rag_ingest_documents_total.labels(status="error").inc(len(errors))
    return IngestResponse(
        created=created,
        new_versions=new_versions,
        unchanged=unchanged,
        batch_duplicates=batch_duplicates,
        chunks_written=chunks,
        errors=errors,
    )


def _suffix_for(name_or_url: str, content_type: str) -> str:
    path = urlparse(name_or_url).path if "://" in name_or_url else name_or_url
    suffix = Path(path).suffix.lower()
    if suffix:
        return suffix
    if content_type in _CONTENT_TYPE_SUFFIX:
        return _CONTENT_TYPE_SUFFIX[content_type]
    return ".html" if content_type.startswith("text/") else ".txt"


async def _extract_bytes(data: bytes, *, suffix: str) -> str:
    """Extract text from raw bytes by staging them in a temp file with the right suffix."""
    if not is_supported(suffix):
        suffix = ".txt"  # unknown type → best-effort plaintext read
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / f"upload{suffix}"
        path.write_bytes(data)
        return await asyncio.to_thread(extract_file, path)


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    body: IngestRequest,
    request: Request,
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    principal: Principal = Depends(get_current_principal),
) -> IngestResponse:
    security = request.app.state.settings.security
    for d in body.documents:
        _enforce_editor(
            security, principal, access_policy=d.access_policy, trust_score=d.trust_score
        )
    raw = [
        RawDocument(
            text=d.text,
            source=d.source,
            source_uri=d.source_uri,
            title=d.title,
            author=d.author,
            trust_score=d.trust_score,
            access_policy=d.access_policy,
            tenant_id=principal.tenant_id,
        )
        for d in body.documents
    ]
    return await _ingest(pipeline, raw)


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    request: Request,
    files: list[UploadFile] = File(
        ..., description="One or more raw documents (PDF/DOCX/PPTX/XLSX/HTML/MD/TXT/...)."
    ),
    trust_score: float = Form(_DEFAULT_TRUST, description=_TRUST_SCORE_DESC),
    access_policy: list[str] | None = Form(
        None, description=_ACCESS_POLICY_DESC + " Repeat the field for multiple groups."
    ),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    principal: Principal = Depends(get_current_principal),
) -> IngestResponse:
    """Upload raw files; the server extracts text via markitdown, then chunks + indexes."""
    policy = access_policy or []
    _enforce_editor(
        request.app.state.settings.security,
        principal,
        access_policy=policy,
        trust_score=trust_score,
    )

    raw: list[RawDocument] = []
    errors: list[str] = []
    for upload in files:
        name = upload.filename or "upload"
        suffix = _suffix_for(name, upload.content_type or "")
        try:
            data = await upload.read()
            text = await _extract_bytes(data, suffix=suffix)
            if not text.strip():
                errors.append(f"{name}: no extractable text")
                continue
            raw.append(
                RawDocument(
                    text=text,
                    source=infer_source(suffix),
                    source_uri=name,
                    title=Path(name).stem,
                    trust_score=trust_score,
                    access_policy=policy,
                    tenant_id=principal.tenant_id,
                    extra={"filename": name},
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolate per-file extraction failures
            _logger.warning("upload_extract_failed", filename=name, error=str(exc))
            errors.append(f"{name}: {exc}")

    return await _ingest(pipeline, raw, extra_errors=errors)


@router.post("/ingest/url", response_model=IngestResponse)
async def ingest_url(
    body: UrlIngestRequest,
    request: Request,
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    principal: Principal = Depends(get_current_principal),
) -> IngestResponse:
    """Fetch remote documents (SSRF-guarded), extract, then chunk + index."""
    _enforce_editor(
        request.app.state.settings.security,
        principal,
        access_policy=body.access_policy,
        trust_score=body.trust_score,
    )

    raw: list[RawDocument] = []
    errors: list[str] = []
    for url in body.urls:
        try:
            fetched = await fetch_url(url)
            suffix = _suffix_for(fetched.url, fetched.content_type)
            text = await _extract_bytes(fetched.content, suffix=suffix)
            if not text.strip():
                errors.append(f"{url}: no extractable text")
                continue
            raw.append(
                RawDocument(
                    text=text,
                    source=infer_source(suffix),
                    source_uri=fetched.url,
                    title=Path(urlparse(fetched.url).path).stem or urlparse(fetched.url).netloc,
                    trust_score=body.trust_score,
                    access_policy=body.access_policy,
                    tenant_id=principal.tenant_id,
                )
            )
        except UnsafeUrlError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - isolate per-url failures
            _logger.warning("url_ingest_failed", url=url, error=str(exc))
            errors.append(f"{url}: {exc}")

    return await _ingest(pipeline, raw, extra_errors=errors)
