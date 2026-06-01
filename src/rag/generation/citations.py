"""Citation parsing, mapping, and post-generation validation (PRD §4.8).

After generation we:

* extract ``[Cn]`` tags from the answer,
* map each valid tag to a :class:`Citation` referencing the real chunk,
* flag **invalid** tags (no such block) and **uncited** factual sentences.

A response with uncited factual claims or fabricated citations is unfaithful; the pipeline
uses :attr:`CitationValidation.is_valid` to decide whether to accept, repair, or reject it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from rag.domain.models import Citation, RetrievedChunk
from rag.generation.prompts import INSUFFICIENT_EVIDENCE, chunk_label

_TAG = re.compile(r"\[C(\d+)\]")
# Sentence splitter: break on ., !, ? followed by whitespace.
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# Leading citation tags on a fragment (e.g. "[C1] Next claim..."). Such tags follow the
# previous sentence's terminal punctuation, so they cite *that* sentence, not this one.
_LEADING_TAGS = re.compile(r"^((?:\[C\d+\]\s*)+)(.*)$", re.DOTALL)


def extract_tags(text: str) -> list[int]:
    """Return the 1-based block indices cited in the text, in order of appearance."""
    return [int(m) for m in _TAG.findall(text)]


@dataclass(slots=True)
class CitationValidation:
    citations: list[Citation] = field(default_factory=list)
    invalid_tags: list[int] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.invalid_tags and not self.uncited_sentences


def _is_factual(sentence: str) -> bool:
    """Heuristic: a sentence long enough to assert a fact (skip filler/headers)."""
    return len(sentence.split()) >= 4


def validate(text: str, chunks: Sequence[RetrievedChunk]) -> CitationValidation:
    """Validate the answer's citations against the retrieved context."""
    result = CitationValidation()
    stripped = text.strip()
    # The explicit fallback sentinel needs no citations.
    if stripped == INSUFFICIENT_EVIDENCE:
        return result

    valid_range = range(1, len(chunks) + 1)
    seen: set[int] = set()
    for tag in extract_tags(text):
        if tag in valid_range:
            seen.add(tag)
        elif tag not in result.invalid_tags:
            result.invalid_tags.append(tag)

    # Map cited blocks (in order) to Citation objects.
    result.citations = [
        Citation(
            chunk_id=chunks[i - 1].chunk.chunk_id,
            document_id=chunks[i - 1].chunk.document_id,
            source_uri=chunks[i - 1].chunk.metadata.source_uri,
            label=chunk_label(chunks[i - 1]),
            quote=chunks[i - 1].chunk.text[:200],
        )
        for i in sorted(seen)
    ]

    # Any factual sentence without a citation tag is an uncited claim. Citations are
    # commonly written *after* the terminal punctuation ("Claim one. [C1] Claim two. [C1]"),
    # where the sentence splitter leaves each tag leading the *next* fragment. Such a leading
    # tag actually cites the preceding sentence, so we move it back before checking — this
    # also absorbs a pure tag-only trailing fragment ("...release. [C1]").
    sentences: list[str] = []
    for raw in _SENTENCE.split(stripped):
        s = raw.strip()
        if not s:
            continue
        lead = _LEADING_TAGS.match(s)
        if lead and sentences:
            tags, rest = lead.group(1).strip(), lead.group(2).strip()
            sentences[-1] = f"{sentences[-1]} {tags}"
            if rest:
                sentences.append(rest)
        else:
            sentences.append(s)

    for s in sentences:
        if _is_factual(s) and not _TAG.search(s):
            result.uncited_sentences.append(s)

    return result
