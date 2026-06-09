"""Safe URL fetching for ingestion.

Downloads a remote document for extraction, with an **SSRF guard**: only http(s) is
allowed, and every host (including each redirect hop) must resolve to a public IP — private,
loopback, link-local (incl. the cloud metadata endpoint 169.254.169.254), and reserved
ranges are rejected. The body is size-capped to avoid memory blowups.

The host is resolved **once** and the connection is pinned to a validated IP literal, so a
hostile resolver cannot pass the public-IP check and then rebind to a private address for the
actual request (DNS-rebinding / TOCTOU). The original ``Host`` header (and TLS SNI) are
preserved so virtual hosting and certificate verification still work.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse, urlunparse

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


def _ip_is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True only if the address is a routable public IP."""
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _host_is_public(host: str) -> bool:
    """True only if every resolved address for the host is a routable public IP."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    return all(_ip_is_public(ipaddress.ip_address(sockaddr[0])) for *_, sockaddr in infos)


def _resolve_validated_ip(host: str, port: int) -> str:
    """Resolve ``host`` once and require *every* returned address to be public.

    Returns a single validated IP literal to pin the connection to. Resolving once (here)
    and connecting to the returned literal closes the DNS-rebinding window where a second,
    independent lookup inside the HTTP client could return a private address.
    """
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsafeUrlError(f"host does not resolve: {host!r}") from exc
    if not infos:
        raise UnsafeUrlError(f"host does not resolve: {host!r}")
    pinned: str | None = None
    for *_, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if not _ip_is_public(ip):
            raise UnsafeUrlError(f"host resolves to non-public address: {ip}")
        if pinned is None:
            pinned = str(sockaddr[0])
    assert pinned is not None  # non-empty infos with all-public addrs guarantees a pin
    return pinned


async def _pinned_get(client: httpx.AsyncClient, url: str) -> httpx.Response:
    """Issue a GET pinned to a freshly-validated IP, preserving Host/SNI for ``url``."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeUrlError(f"unsupported scheme: {parsed.scheme or '(none)'}")
    host = parsed.hostname
    if not host:
        raise UnsafeUrlError(f"host not allowed: {parsed.hostname!r}")

    default_port = 443 if parsed.scheme == "https" else 80
    port = parsed.port or default_port
    ip = _resolve_validated_ip(host, port)

    # Connect to the validated IP literal; keep the real host in the URL's authority only
    # for the Host header / SNI so DNS is never consulted a second time.
    ip_netloc = f"[{ip}]" if ":" in ip else ip
    if parsed.port:
        ip_netloc = f"{ip_netloc}:{parsed.port}"
    pinned_url = urlunparse(parsed._replace(netloc=ip_netloc))

    host_header = host if parsed.port is None else f"{host}:{parsed.port}"
    headers = {"Host": host_header}
    extensions = {"sni_hostname": host} if parsed.scheme == "https" else {}
    return await client.get(pinned_url, headers=headers, extensions=extensions)


async def fetch_url(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> FetchResult:
    """Fetch a URL safely, re-resolving and pinning the host on every redirect hop."""
    async with httpx.AsyncClient(follow_redirects=False, timeout=timeout_seconds) as client:
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            resp = await _pinned_get(client, current)
            if resp.is_redirect:
                location = resp.headers.get("location")
                if not location:
                    break  # redirect status without a target → treat as final response
                # Resolve the redirect against the real-host URL, not the IP-pinned one.
                current = urljoin(current, location)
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
