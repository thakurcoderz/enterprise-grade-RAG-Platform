"""Safe URL fetching for ingestion.

Downloads a remote document for extraction, with an **SSRF guard**: only http(s) is
allowed, and every host (including each redirect hop) must resolve to a public IP — private,
loopback, link-local (incl. the cloud metadata endpoint 169.254.169.254), and reserved
ranges are rejected. The body is size-capped to avoid memory blowups.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from rag.observability.logging import get_logger

_logger = get_logger("ingestion.web")

DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_TIMEOUT_SECONDS = 20.0
_MAX_REDIRECTS = 5


class UnsafeUrlError(ValueError):
    """Raised when a URL is disallowed (bad scheme or non-public host)."""


@dataclass(slots=True)
class FetchResult:
    url: str  # final URL after redirects
    content: bytes
    content_type: str


def _host_is_public(host: str) -> bool:
    """True only if every resolved address for the host is a routable public IP."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for *_, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    return True


def _validate(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeUrlError(f"unsupported scheme: {parsed.scheme or '(none)'}")
    if not parsed.hostname or not _host_is_public(parsed.hostname):
        raise UnsafeUrlError(f"host not allowed: {parsed.hostname!r}")


async def fetch_url(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> FetchResult:
    """Fetch a URL safely, validating the host on every redirect hop."""
    async with httpx.AsyncClient(follow_redirects=False, timeout=timeout_seconds) as client:
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            _validate(current)
            resp = await client.get(current)
            if resp.is_redirect and resp.next_request is not None:
                current = str(resp.next_request.url)
                continue
            resp.raise_for_status()
            declared = resp.headers.get("content-length")
            if declared is not None and int(declared) > max_bytes:
                raise UnsafeUrlError("response exceeds size limit")
            content = resp.content
            if len(content) > max_bytes:
                raise UnsafeUrlError("response exceeds size limit")
            content_type = resp.headers.get("content-type", "").split(";")[0].strip()
            return FetchResult(url=current, content=content, content_type=content_type)
    raise UnsafeUrlError("too many redirects")
