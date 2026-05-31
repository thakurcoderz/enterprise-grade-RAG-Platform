"""Prompt construction for constrained, citation-grounded generation (PRD §4.7–4.8).

Retrieved chunks are rendered as numbered context blocks tagged ``[C1] … [CK]``. The
system prompt forbids outside knowledge and requires every factual sentence to cite the
supporting block(s) with their tag. Numeric tags are trivial and unambiguous to parse and
validate (see :mod:`rag.generation.citations`), and each maps back to a real chunk.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.domain.models import RetrievedChunk

SYSTEM_PROMPT = """You are an enterprise question-answering assistant. Follow these rules strictly:

1. Answer ONLY using the information in the provided CONTEXT blocks. Do not use outside \
knowledge or make assumptions.
2. Every factual sentence MUST end with a citation naming the supporting block(s), e.g. \
"The deployment failed due to a timeout [C3]." Cite multiple blocks as [C1][C4] when needed.
3. If the context does not contain enough information to answer, reply exactly: \
"Insufficient evidence to answer reliably." and nothing else.
4. Do not fabricate citations. Only cite blocks that actually support the statement.
5. Be concise and factual. Do not include information that isn't grounded in the context."""

# Sentinel the model is instructed to emit when evidence is insufficient.
INSUFFICIENT_EVIDENCE = "Insufficient evidence to answer reliably."


def chunk_tag(index: int) -> str:
    """Citation tag for the 1-based context block index."""
    return f"C{index}"


def chunk_label(chunk: RetrievedChunk) -> str:
    """Human-facing citation label, e.g. ``Doc-1a2b3c, Chunk-4`` (PRD §4.8)."""
    return f"Doc-{chunk.chunk.document_id[:6]}, Chunk-{chunk.chunk.ordinal}"


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered, labeled context blocks."""
    blocks = []
    for i, rc in enumerate(chunks, start=1):
        header = f"[{chunk_tag(i)}] ({chunk_label(rc)})"
        blocks.append(f"{header}\n{rc.chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    context = format_context(chunks) if chunks else "(no context retrieved)"
    return f"CONTEXT:\n{context}\n\nQUESTION:\n{query.strip()}\n\nANSWER:"
