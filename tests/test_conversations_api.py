import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_condenser, get_rag_pipeline
from rag.config import get_settings
from rag.domain.models import Answer, Citation, ConfidenceScore
from tests._fake_conv_repo import install_fake_conversation_repo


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
    install_fake_conversation_repo(app)
    with TestClient(app) as c:
        yield c


def test_create_then_list_then_get(client):
    created = client.post("/conversations", json={"first_message": "What is X?"}).json()
    cid = created["conversation_id"]
    assert created["title"] == "What is X?"
    assert created["messages"][0]["role"] == "user"
    assert created["messages"][1]["role"] == "assistant"

    listed = client.get("/conversations").json()
    assert any(c["conversation_id"] == cid for c in listed["conversations"])

    got = client.get(f"/conversations/{cid}").json()
    assert len(got["messages"]) == 2


def test_turn_appends_and_returns_assistant(client):
    cid = client.post("/conversations", json={}).json()["conversation_id"]
    resp = client.post(f"/conversations/{cid}/messages", json={"text": "hello"}).json()
    assert resp["role"] == "assistant"
    assert resp["citations"][0]["label"] == "C1"


def test_get_other_conversation_is_404(client):
    assert client.get("/conversations/does-not-exist").status_code == 404
