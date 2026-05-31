"""Text normalization and content hashing.

Normalization makes dedup/version-detection stable against trivial formatting noise
(CRLF, trailing whitespace, repeated blank lines, BOM) without altering meaningful
content. The ``content_hash`` is computed over normalized text so two ingests of the
same document — even from different sources/encodings — collapse to one version.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WS_RUN = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Return canonicalized text suitable for hashing and chunking."""
    # Normalize unicode and strip a leading BOM.
    text = unicodedata.normalize("NFC", text).lstrip("﻿")
    # Unify newlines.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse intra-line whitespace runs and trim line-trailing whitespace.
    lines = [_WS_RUN.sub(" ", line).rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Collapse 3+ blank lines to a single blank line; trim document ends.
    text = _BLANK_LINES.sub("\n\n", text).strip()
    return text


def compute_content_hash(text: str) -> str:
    """SHA-256 hex digest of the normalized text (deterministic, 64 chars)."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()
