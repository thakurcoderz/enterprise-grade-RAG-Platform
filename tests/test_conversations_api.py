import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_condenser, get_rag_pipeline, get_session, get_turn_router
from rag.api.routes import conversations as conv_routes
from rag.chat.intent import TurnRouter
from rag.config import get_settings
from rag.domain.models import Answer, Citation, ConfidenceScore
from tests._fake_conv_repo import FakeConversationRepository, install_fake_conversation_repo
from tests.helpers import ScriptedLLM


class _FakeCondenser:
    async def condense(self, history, question):
        return question


class _FakePipeline:
    async def answer(self, query, *, tenant_id, access_roles, trace_id):
        return Answer(
            query=query, text="Grounded [C1].",
            citations=[Citation(chunk_id="c", document_id="d", label="C1")],
            confidence=ConfidenceScore(value=0.6, freshness=0.5, source_quality=0.5,
                                       retriever_agreement=0.5, semantic_alignment=0.5),
        )


@pytest.fixture
def client():
    app = create_app(get_settings(), build_context=False)
    app.dependency_overrides[get_current_principal] = lambda: Principal(
        subject="alice", tenant_id="t1", roles=["eng"], is_admin=False
    )
    app.dependency_overrides[get_condenser] = lambda: _FakeCondenser()
    app.dependency_overrides[get_rag_pipeline] = lambda: _FakePipeline()
    app.dependency_overrides[get_turn_router] = lambda: TurnRouter(ScriptedLLM(["KNOWLEDGE"]))
    install_fake_conversation_repo(app)
    with TestClient(app) as c:
        yield c


def test_create_then_list_then_get(client):
    created = client.post("/conversations", json={"first_message": "What is X?"}).json()
    cid = created["conversation_id"]
    assert created["title"] == "What is X?"
    # create now persists only the user message; the assistant reply comes via /stream
    assert created["messages"][0]["role"] == "user"
    assert len(created["messages"]) == 1

    listed = client.get("/conversations").json()
    assert any(c["conversation_id"] == cid for c in listed["conversations"])

    got = client.get(f"/conversations/{cid}").json()
    assert len(got["messages"]) == 1


def test_turn_appends_and_returns_assistant(client):
    cid = client.post("/conversations", json={}).json()["conversation_id"]
    resp = client.post(f"/conversations/{cid}/messages", json={"text": "hello"}).json()
    assert resp["role"] == "assistant"
    assert resp["citations"][0]["label"] == "C1"


def test_get_other_conversation_is_404(client):
    assert client.get("/conversations/does-not-exist").status_code == 404


def _client_for(subject: str, tenant_id: str = "t1") -> TestClient:
    """Build a TestClient for the given principal WITHOUT resetting the shared fake store."""
    app = create_app(get_settings(), build_context=False)
    app.dependency_overrides[get_current_principal] = lambda: Principal(
        subject=subject, tenant_id=tenant_id, roles=["eng"], is_admin=False
    )
    app.dependency_overrides[get_condenser] = lambda: _FakeCondenser()
    app.dependency_overrides[get_rag_pipeline] = lambda: _FakePipeline()
    app.dependency_overrides[get_turn_router] = lambda: TurnRouter(ScriptedLLM(["KNOWLEDGE"]))
    # Reuse FakeConversationRepository WITHOUT resetting its class-level store,
    # so alice's data (written via `client`) is visible to this new client.
    app.dependency_overrides[conv_routes.get_conversation_repo] = (
        lambda: FakeConversationRepository()
    )
    app.dependency_overrides[get_session] = lambda: None
    return TestClient(app)


def test_other_user_cannot_access_existing_conversation(client):
    """Cross-user 404 isolation: an existing conversation owned by alice must
    return 404 on all mutating and read endpoints when accessed by bob."""
    # alice creates a conversation — the fake store now holds this conversation
    resp = client.post("/conversations", json={"first_message": "secret"})
    assert resp.status_code == 200, resp.text
    cid = resp.json()["conversation_id"]

    # bob shares the same in-memory store but has a different subject
    bob = _client_for("bob")

    # all four endpoints must return 404 for bob (not 200 or 403/401)
    assert bob.get(f"/conversations/{cid}").status_code == 404
    assert bob.post(f"/conversations/{cid}/messages", json={"text": "x"}).status_code == 404
    assert bob.patch(f"/conversations/{cid}", json={"title": "hijack"}).status_code == 404
    assert bob.delete(f"/conversations/{cid}").status_code == 404

    # alice can still read her conversation intact — no leak, no mutation
    got = client.get(f"/conversations/{cid}").json()
    assert got["conversation_id"] == cid
    assert len(got["messages"]) == 1  # only the user message (create no longer generates)
