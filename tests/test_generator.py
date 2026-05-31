"""Tests for the constrained generator (citation enforcement + corrective retry)."""

from __future__ import annotations

from rag.domain.models import Chunk, DocumentMetadata, RetrievedChunk, SourceType
from rag.generation.generator import ConstrainedGenerator
from rag.generation.prompts import INSUFFICIENT_EVIDENCE
from tests.helpers import ScriptedLLM


def _chunks() -> list[RetrievedChunk]:
    meta = DocumentMetadata(source=SourceType.PLAINTEXT)
    return [
        RetrievedChunk(
            chunk=Chunk(
                document_id=f"d{i}", version_id="v", ordinal=i, text=f"evidence {i}", metadata=meta
            ),
            score=1.0,
        )
        for i in range(2)
    ]


async def test_grounded_answer_accepted_first_try() -> None:
    llm = ScriptedLLM(["The deployment timed out [C1]."])
    gen = ConstrainedGenerator(llm)
    out = await gen.generate("why did it fail?", _chunks())
    assert out.is_grounded
    assert not out.is_insufficient
    assert len(out.validation.citations) == 1
    assert len(llm.calls) == 1


async def test_uncited_claim_triggers_corrective_retry() -> None:
    # First response has an uncited factual sentence; retry fixes it.
    llm = ScriptedLLM(
        [
            "The system definitely failed because of bad luck and gremlins.",
            "The deployment timed out [C2].",
        ]
    )
    gen = ConstrainedGenerator(llm)
    out = await gen.generate("why?", _chunks())
    assert len(llm.calls) == 2  # retried once
    assert out.is_grounded
    assert out.validation.citations[0].document_id == "d1"


async def test_insufficient_evidence_passthrough() -> None:
    llm = ScriptedLLM([INSUFFICIENT_EVIDENCE])
    gen = ConstrainedGenerator(llm)
    out = await gen.generate("unanswerable?", _chunks())
    assert out.is_insufficient
    assert out.is_grounded
    assert len(llm.calls) == 1
