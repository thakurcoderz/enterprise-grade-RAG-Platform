"""run_turn_stream: relays events, persists user+assistant, resumes trailing-user turns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.chat.intent import TurnRouter
from rag.chat.service import run_turn_stream
from rag.chunking.semantic import SemanticChunker
from rag.config import RetrievalSettings
from rag.domain.models import Document, DocumentMetadata, SourceType
from rag.embedding.service import IndexingService
from rag.generation.condense import QuestionCondenser
from rag.generation.generator import ConstrainedGenerator
from rag.ingestion.normalize import compute_content_hash
from rag.providers.memory import HashEmbeddingProvider, InMemoryVectorStore
from rag.providers.reranker import IdentityReranker
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RagPipeline
from rag.retrieval.stream import FinalEvent, StatusEvent, TokenEvent
from tests.helpers import ScriptedLLM


@dataclass
class _Msg:
    role: str
    content: str


@dataclass
class _FakeRepo:
    rows: list[_Msg] = field(default_factory=list)

    async def messages(self, conversation_id: str) -> list[_Msg]:
        return list(self.rows)

    async def add_message(self, conversation_id: str, *, role: str, content: str,
                          citations: Any = None, confidence: Any = None,
                          is_fallback: bool = False) -> _Msg:
        m = _Msg(role=role, content=content)
        self.rows.append(m)
        return m


def _doc(text: str) -> Document:
    return Document(text=text, content_hash=compute_content_hash(text),
                    metadata=DocumentMetadata(source=SourceType.PLAINTEXT))


async def _pipeline(llm: ScriptedLLM) -> RagPipeline:
    store = InMemoryVectorStore()
    svc = IndexingService(SemanticChunker(min_tokens=4), HashEmbeddingProvider(dim=256), store)
    await svc.index_document(_doc("the production deployment failed because of a database timeout"))
    settings = RetrievalSettings(top_k=10, rerank_top_n=5, confidence_threshold=0.0)
    retriever = HybridRetriever(HashEmbeddingProvider(dim=256), store, settings)
    return RagPipeline(retriever, IdentityReranker(), ConstrainedGenerator(llm), settings)


# QuestionCondenser with a no-history shortcut needs an LLM only for follow-ups; pass a
# scripted one that echoes the standalone question if it's ever called.
def _condenser() -> QuestionCondenser:
    return QuestionCondenser(ScriptedLLM(["why did the deployment fail?"]))


def _router(responses: list[str]) -> TurnRouter:
    return TurnRouter(ScriptedLLM(responses))


async def test_run_turn_stream_persists_user_then_assistant() -> None:
    repo = _FakeRepo()
    answer_text = "The deployment failed due to a database timeout [C1]."
    pipeline = await _pipeline(ScriptedLLM([answer_text]))
    events = [e async for e in run_turn_stream(
        repo, _condenser(), pipeline, _router(["KNOWLEDGE"]),
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="why did the deployment fail?", trace_id=None,
    )]
    assert any(isinstance(e, TokenEvent) for e in events)
    assert [m.role for m in repo.rows] == ["user", "assistant"]
    assert repo.rows[0].content == "why did the deployment fail?"
    assert "[C1]" in repo.rows[1].content


async def test_run_turn_stream_resumes_trailing_user_without_duplicating() -> None:
    # Simulates the new-chat flow: the user message is already persisted by create.
    repo = _FakeRepo(rows=[_Msg(role="user", content="why did the deployment fail?")])
    answer_text = "The deployment failed due to a database timeout [C1]."
    pipeline = await _pipeline(ScriptedLLM([answer_text]))
    events = [e async for e in run_turn_stream(
        repo, _condenser(), pipeline, _router(["KNOWLEDGE"]),
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="why did the deployment fail?", trace_id=None,
    )]
    final = [e for e in events if isinstance(e, FinalEvent)][-1]
    assert final.answer.citations
    # Exactly one user row (not duplicated) + the new assistant row.
    assert [m.role for m in repo.rows] == ["user", "assistant"]


async def test_run_turn_stream_conversational_skips_retrieval() -> None:
    repo = _FakeRepo()

    class _NoRetrievalPipeline:
        async def answer_stream(self, *a: object, **k: object):
            raise AssertionError("retrieval must not run for a conversational turn")
            yield  # pragma: no cover - makes this an async generator

    events = [e async for e in run_turn_stream(
        repo, _condenser(), _NoRetrievalPipeline(), _router(["CONVERSATIONAL", "Hey there!"]),
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="Hoola amigos", trace_id=None,
    )]
    assert any(isinstance(e, StatusEvent) and e.phase == "generating" for e in events)
    final = [e for e in events if isinstance(e, FinalEvent)][-1]
    assert final.answer.is_fallback is False
    assert final.answer.citations == []
    assert final.answer.confidence is None
    assert "".join(e.delta for e in events if isinstance(e, TokenEvent)) == "Hey there!"
    assert [m.role for m in repo.rows] == ["user", "assistant"]
    assert repo.rows[1].content == "Hey there!"


async def test_run_turn_stream_knowledge_still_retrieves() -> None:
    repo = _FakeRepo()
    answer_text = "The deployment failed due to a database timeout [C1]."
    pipeline = await _pipeline(ScriptedLLM([answer_text]))
    events = [e async for e in run_turn_stream(
        repo, _condenser(), pipeline, _router(["KNOWLEDGE"]),
        conversation_id="c1", tenant_id="default", access_roles=None,
        text="why did the deployment fail?", trace_id=None,
    )]
    final = [e for e in events if isinstance(e, FinalEvent)][-1]
    assert final.answer.citations  # RAG path produced citations
