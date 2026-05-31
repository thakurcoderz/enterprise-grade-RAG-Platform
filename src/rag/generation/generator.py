"""Constrained generator: grounded answer + enforced citations.

Builds the grounding prompt from retrieved chunks, calls the LLM at temperature 0, then
validates citations. If the first answer has uncited claims or fabricated citations, it
makes one corrective retry with the validation feedback appended before giving up — at
which point the pipeline's fallback policy (Phase 4) takes over.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag.domain.models import RetrievedChunk
from rag.generation.citations import CitationValidation, validate
from rag.generation.prompts import (
    INSUFFICIENT_EVIDENCE,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from rag.observability.logging import get_logger
from rag.providers.base import LLMProvider

_logger = get_logger("generation.generator")


@dataclass(slots=True)
class GenerationOutput:
    text: str
    validation: CitationValidation
    is_insufficient: bool

    @property
    def is_grounded(self) -> bool:
        """True when the answer is the fallback sentinel or passes citation validation."""
        return self.is_insufficient or self.validation.is_valid


class ConstrainedGenerator:
    def __init__(self, llm: LLMProvider, *, max_tokens: int = 800) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    async def generate(
        self, query: str, chunks: Sequence[RetrievedChunk]
    ) -> GenerationOutput:
        user = build_user_prompt(query, chunks)
        raw = await self._llm.complete(system=SYSTEM_PROMPT, user=user, max_tokens=self._max_tokens)
        text = raw.strip()
        output = self._evaluate(text, chunks)
        if output.is_grounded:
            return output

        # One corrective retry with explicit feedback about the violations.
        _logger.info(
            "regenerating_for_citations",
            invalid_tags=output.validation.invalid_tags,
            uncited=len(output.validation.uncited_sentences),
        )
        feedback = self._feedback(output.validation)
        retry_text = (
            await self._llm.complete(
                system=SYSTEM_PROMPT, user=f"{user}\n\n{feedback}", max_tokens=self._max_tokens
            )
        ).strip()
        return self._evaluate(retry_text, chunks)

    @staticmethod
    def _evaluate(text: str, chunks: Sequence[RetrievedChunk]) -> GenerationOutput:
        is_insufficient = text.strip() == INSUFFICIENT_EVIDENCE
        return GenerationOutput(
            text=text, validation=validate(text, chunks), is_insufficient=is_insufficient
        )

    @staticmethod
    def _feedback(v: CitationValidation) -> str:
        problems = []
        if v.invalid_tags:
            tags = ", ".join(f"[C{t}]" for t in v.invalid_tags)
            problems.append(f"You cited blocks that do not exist: {tags}.")
        if v.uncited_sentences:
            problems.append(
                "These sentences lack a citation and must cite a context block or be removed: "
                + " | ".join(v.uncited_sentences[:3])
            )
        return (
            "Your previous answer violated the citation rules. "
            + " ".join(problems)
            + " Rewrite the answer so every factual sentence cites a valid [Cn] block, "
            "or reply exactly 'Insufficient evidence to answer reliably.'"
        )
