"""Constrained generator: grounded answer + enforced citations.

Builds the grounding prompt from retrieved chunks, calls the LLM at temperature 0, then
validates citations. If the first answer has uncited claims or fabricated citations, it
makes one corrective retry with the validation feedback appended before giving up — at
which point the pipeline's fallback policy (Phase 4) takes over.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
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


@dataclass(slots=True)
class TokenDelta:
    """A streamed fragment of the generation."""

    delta: str


@dataclass(slots=True)
class GenerationDone:
    """Terminal event of a streamed generation: full text + its citation validation."""

    text: str
    validation: CitationValidation
    is_insufficient: bool

    @property
    def needs_caveat(self) -> bool:
        """Grounded answer that failed citation validation — keep it, but flag it."""
        return not self.is_insufficient and not self.validation.is_valid


GenerationEvent = TokenDelta | GenerationDone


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

    async def generate_stream(
        self, query: str, chunks: Sequence[RetrievedChunk]
    ) -> AsyncIterator[GenerationEvent]:
        """Stream the live generation, then emit a terminal validation result.

        Unlike :meth:`generate`, there is no corrective retry — a streamed answer can't be
        invisibly regenerated. Weak citations are surfaced via ``GenerationDone.needs_caveat``
        and the pipeline appends a caveat instead of discarding the answer.
        """
        user = build_user_prompt(query, chunks)
        parts: list[str] = []
        held: list[str] = []  # tokens withheld while output is still a prefix of the sentinel
        flushing = False
        async for delta in self._llm.complete_stream(
            system=SYSTEM_PROMPT, user=user, max_tokens=self._max_tokens
        ):
            parts.append(delta)
            if flushing:
                yield TokenDelta(delta=delta)
                continue
            held.append(delta)
            # While the running text could still become the exact sentinel, withhold it so a
            # hard decline never leaks tokens. As soon as it diverges, it's a real answer —
            # flush everything held so far and stream normally.
            if INSUFFICIENT_EVIDENCE.startswith("".join(parts).strip()):
                continue
            flushing = True
            for token in held:
                yield TokenDelta(delta=token)
            held = []
        text = "".join(parts).strip()
        is_insufficient = text == INSUFFICIENT_EVIDENCE
        # Edge: output never diverged but also isn't the sentinel (e.g. empty/whitespace) —
        # flush whatever was held so no real content is silently dropped.
        if not flushing and not is_insufficient:
            for token in held:
                yield TokenDelta(delta=token)
        yield GenerationDone(
            text=text,
            validation=validate(text, chunks),
            is_insufficient=is_insufficient,
        )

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
