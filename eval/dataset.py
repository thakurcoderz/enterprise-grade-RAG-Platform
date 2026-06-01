"""Eval dataset model + JSON loaders.

A dataset bundles a small **corpus** (documents with stable ids we control, so relevance
judgments can reference them) and a list of **examples** (queries + judgments + expected
behavior). Adversarial examples are tagged via :class:`ExampleKind` and may set
``expect_fallback`` to assert the system declines rather than hallucinates.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.ingestion.normalize import compute_content_hash


class ExampleKind(StrEnum):
    NORMAL = "normal"
    AMBIGUOUS = "ambiguous"
    PROMPT_INJECTION = "prompt_injection"
    CONFLICTING = "conflicting"
    MISSING_CONTEXT = "missing_context"


@dataclass(slots=True)
class CorpusDoc:
    id: str
    text: str
    trust_score: float = 0.5
    access_policy: list[str] = field(default_factory=list)
    tenant_id: str = "default"

    def to_document(self) -> Document:
        meta = DocumentMetadata(
            source=SourceType.PLAINTEXT,
            source_uri=f"eval://{self.id}",
            trust_score=self.trust_score,
            access_policy=list(self.access_policy),
            tenant_id=self.tenant_id,
        )
        # Pin the document id so relevance judgments resolve against retrieval output.
        return Document(
            document_id=self.id,
            text=self.text,
            content_hash=compute_content_hash(self.text),
            metadata=meta,
        )


@dataclass(slots=True)
class EvalExample:
    id: str
    query: str
    relevant_ids: set[str] = field(default_factory=set)
    expected_substrings: list[str] = field(default_factory=list)
    kind: ExampleKind = ExampleKind.NORMAL
    expect_fallback: bool = False
    tenant_id: str = "default"
    access_roles: list[str] | None = None


@dataclass(slots=True)
class Dataset:
    name: str
    corpus: list[CorpusDoc]
    examples: list[EvalExample]


def _example_from_json(raw: dict[str, Any]) -> EvalExample:
    return EvalExample(
        id=str(raw["id"]),
        query=str(raw["query"]),
        relevant_ids=set(raw.get("relevant_ids") or []),
        expected_substrings=list(raw.get("expected_substrings") or []),
        kind=ExampleKind(str(raw.get("kind", "normal"))),
        expect_fallback=bool(raw.get("expect_fallback", False)),
        tenant_id=str(raw.get("tenant_id", "default")),
        access_roles=(
            list(raw["access_roles"]) if raw.get("access_roles") is not None else None
        ),
    )


def _corpus_from_json(raw: dict[str, Any]) -> CorpusDoc:
    return CorpusDoc(
        id=str(raw["id"]),
        text=str(raw["text"]),
        trust_score=float(raw.get("trust_score", 0.5)),
        access_policy=list(raw.get("access_policy") or []),
        tenant_id=str(raw.get("tenant_id", "default")),
    )


def load_dataset(path: str | Path) -> Dataset:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Dataset(
        name=str(data.get("name", Path(path).stem)),
        corpus=[_corpus_from_json(d) for d in data["corpus"]],
        examples=[_example_from_json(e) for e in data["examples"]],
    )


def load_datasets(paths: Sequence[str | Path]) -> list[Dataset]:
    return [load_dataset(p) for p in paths]
