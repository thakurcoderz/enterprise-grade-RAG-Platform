"""Streaming endpoint + create-persists-user-only behavior."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest

from rag.api.app import create_app
from rag.api.auth import Principal, sign_token
from rag.api.deps import get_condenser, get_rag_pipeline, get_turn_router
from rag.chat.intent import TurnRouter
from rag.config import SecuritySettings, Settings
from rag.domain.models import Answer, Citation, ConfidenceScore
from rag.retrieval.stream import FinalEvent, StatusEvent, StreamEvent, TokenEvent
from tests._fake_conv_repo import install_fake_conversation_repo
from tests.helpers import ScriptedLLM

# Shared test token secret (matches conftest.py)
_TOKEN_SECRET = "test-secret-please-ignore"


class _FakeCondenser:
    async def condense(self, history: list, question: str) -> str:
        return question


class _FakePipeline:
    """Fake pipeline that supports both answer() and answer_stream()."""

    async def answer(self, query: str, *, tenant_id: str, access_roles: list | None,
                     trace_id: str | None) -> Answer:
        return Answer(
            query=query, text="Grounded [C1].",
            citations=[Citation(chunk_id="c", document_id="d", label="C1")],
            confidence=ConfidenceScore(value=0.6, freshness=0.5, source_quality=0.5,
                                       retriever_agreement=0.5, semantic_alignment=0.5),
        )

    async def answer_stream(
        self, query: str, *, tenant_id: str, access_roles: list | None,
        trace_id: str | None
    ) -> AsyncIterator[StreamEvent]:
        yield StatusEvent(phase="retrieving")
        yield StatusEvent(phase="generating")
        yield TokenEvent(delta="Grounded ")
        yield TokenEvent(delta="[C1].")
        yield FinalEvent(
            answer=Answer(
                query=query, text="Grounded [C1].",
                citations=[Citation(chunk_id="c", document_id="d", label="C1")],
                confidence=ConfidenceScore(value=0.6, freshness=0.5, source_quality=0.5,
                                           retriever_agreement=0.5, semantic_alignment=0.5),
            )
        )


def _auth_headers(subject: str) -> dict[str, str]:
    principal = Principal(subject=subject, tenant_id="t1", roles=["eng"], is_admin=False)
    token = sign_token(principal, _TOKEN_SECRET, ttl_seconds=3600)
    return {"Authorization": f"Bearer {token}"}


def _build_app(turn_router=None) -> object:
    settings = Settings(
        env="development",
        log_level="WARNING",
        security=SecuritySettings(auth_required=True, token_secret=_TOKEN_SECRET),
    )
    app = create_app(settings, build_context=False)
    app.dependency_overrides[get_condenser] = lambda: _FakeCondenser()
    app.dependency_overrides[get_rag_pipeline] = lambda: _FakePipeline()
    app.dependency_overrides[get_turn_router] = turn_router or (
        lambda: TurnRouter(ScriptedLLM(["KNOWLEDGE"]))
    )
    install_fake_conversation_repo(app)
    return app


@asynccontextmanager
async def _async_client(turn_router=None) -> AsyncIterator[httpx.AsyncClient]:
    """Async httpx client wired to a fresh app instance (no Docker/DB needed)."""
    app = _build_app(turn_router)
    transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.mark.asyncio
async def test_create_persists_user_message_only_no_assistant() -> None:
    async with _async_client() as client:
        r = await client.post(
            "/conversations",
            json={"first_message": "why did the deployment fail?"},
            headers=_auth_headers("alice"),
        )
        assert r.status_code == 200
        msgs = r.json()["messages"]
        assert [m["role"] for m in msgs] == ["user"]
        assert msgs[0]["content"] == "why did the deployment fail?"


@pytest.mark.asyncio
async def test_stream_endpoint_returns_event_stream_with_final() -> None:
    async with _async_client() as client:
        created = await client.post(
            "/conversations",
            json={"first_message": "why did the deployment fail?"},
            headers=_auth_headers("alice"),
        )
        cid = created.json()["conversation_id"]
        async with client.stream(
            "POST",
            f"/conversations/{cid}/messages/stream",
            json={"text": "why did the deployment fail?"},
            headers=_auth_headers("alice"),
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = ""
            async for chunk in resp.aiter_text():
                body += chunk
        assert "event: status" in body
        assert "event: final" in body


@pytest.mark.asyncio
async def test_stream_endpoint_cross_user_404() -> None:
    async with _async_client() as client:
        created = await client.post(
            "/conversations",
            json={"first_message": "hi"},
            headers=_auth_headers("alice"),
        )
        cid = created.json()["conversation_id"]
        async with client.stream(
            "POST",
            f"/conversations/{cid}/messages/stream",
            json={"text": "hi"},
            headers=_auth_headers("bob"),
        ) as resp:
            assert resp.status_code == 404


@pytest.mark.asyncio
async def test_stream_endpoint_greeting_returns_conversational_final() -> None:
    factory = lambda: TurnRouter(ScriptedLLM(["CONVERSATIONAL", "Hey there!"]))  # noqa: E731
    async with _async_client(factory) as client:
        created = await client.post(
            "/conversations", json={"first_message": "Hoola amigos"},
            headers=_auth_headers("alice"),
        )
        cid = created.json()["conversation_id"]
        async with client.stream(
            "POST", f"/conversations/{cid}/messages/stream",
            json={"text": "Hoola amigos"}, headers=_auth_headers("alice"),
        ) as resp:
            assert resp.status_code == 200
            body = ""
            async for chunk in resp.aiter_text():
                body += chunk
        assert "event: token" in body
        assert "event: final" in body
        assert "Hey there!" in body
        assert '"is_fallback": false' in body
        assert '"citations": []' in body
