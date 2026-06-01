"""Unit tests for the SSRF-guarded URL fetcher and suffix inference."""

from __future__ import annotations

import pytest

from rag.api.routes.ingest import _suffix_for
from rag.ingestion.sources.web import UnsafeUrlError, _host_is_public, fetch_url


async def test_fetch_rejects_non_http_scheme() -> None:
    with pytest.raises(UnsafeUrlError):
        await fetch_url("ftp://example.com/file")
    with pytest.raises(UnsafeUrlError):
        await fetch_url("file:///etc/passwd")


async def test_fetch_rejects_loopback_and_private_and_metadata() -> None:
    # No network: raw IPs / localhost are classified and rejected before any request.
    for url in (
        "http://localhost/",
        "http://127.0.0.1/",
        "http://10.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata (link-local)
    ):
        with pytest.raises(UnsafeUrlError):
            await fetch_url(url)


def test_host_is_public_classification() -> None:
    assert _host_is_public("127.0.0.1") is False
    assert _host_is_public("10.1.2.3") is False
    assert _host_is_public("169.254.169.254") is False
    assert _host_is_public("definitely-not-a-real-host.invalid") is False  # NXDOMAIN


def test_suffix_inference() -> None:
    assert _suffix_for("report.pdf", "") == ".pdf"
    assert _suffix_for("https://x.com/a/b/notes.md", "") == ".md"
    # No extension → fall back to content-type mapping, then text heuristic.
    assert _suffix_for("https://x.com/page", "text/html") == ".html"
    assert _suffix_for("https://x.com/raw", "application/pdf") == ".pdf"
    assert _suffix_for("https://x.com/raw", "application/octet-stream") == ".txt"
