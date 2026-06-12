from rag.chat.intent import TurnRouter
from rag.chat.service import run_turn, title_for
from rag.domain.models import Answer, Citation, ConfidenceScore
from tests.helpers import ScriptedLLM


def test_title_for_truncates_on_word_boundary():
    assert title_for("hi") == "hi"
    long = "What is the company refund policy for international digital purchases exactly"
    t = title_for(long)
    assert len(t) <= 60 and not t.endswith(" ")


class _FakeRepo:
    def __init__(self):
        self.added = []
        self._history = [("user", "first?"), ("assistant", "ans")]

    async def messages(self, conversation_id):
        class _M:
            def __init__(self, role, content):
                self.role, self.content = role, content
        return [_M(r, c) for r, c in self._history]

    async def add_message(self, conversation_id, *, role, content, citations=None,
                          confidence=None, is_fallback=False):
        rec = {"role": role, "content": content, "citations": citations,
               "confidence": confidence, "is_fallback": is_fallback}
        self.added.append(rec)
        return rec


class _FakeCondenser:
    def __init__(self): self.seen = None
    async def condense(self, history, question):
        self.seen = (list(history), question)
        return "STANDALONE"


class _FakePipeline:
    def __init__(self, answer): self.answer_obj, self.seen_query = answer, None
    async def answer(self, query, *, tenant_id, access_roles, trace_id):
        self.seen_query = query
        return self.answer_obj


async def test_run_turn_condenses_persists_user_then_assistant():
    answer = Answer(
        query="STANDALONE", text="Because [C1].",
        citations=[Citation(chunk_id="x", document_id="d", label="C1")],
        confidence=ConfidenceScore(value=0.7, freshness=0.5, source_quality=0.5,
                                   retriever_agreement=0.5, semantic_alignment=0.5),
        is_fallback=False,
    )
    repo, condenser, pipeline = _FakeRepo(), _FakeCondenser(), _FakePipeline(answer)
    result = await run_turn(
        repo, condenser, pipeline, TurnRouter(ScriptedLLM(["KNOWLEDGE"])),
        conversation_id="c1", tenant_id="t1", access_roles=["eng"],
        text="and its limits?", trace_id="tr",
    )
    assert pipeline.seen_query == "STANDALONE"
    assert [m["role"] for m in repo.added] == ["user", "assistant"]
    assert repo.added[0]["content"] == "and its limits?"
    assert repo.added[1]["content"] == "Because [C1]."
    assert repo.added[1]["citations"] == [{"chunk_id": "x", "document_id": "d",
                                           "source_uri": None, "label": "C1", "quote": None}]
    assert result.role == "assistant"
    assert result.is_fallback is False


async def test_run_turn_conversational_returns_reply_without_pipeline():
    class _ExplodingPipeline:
        async def answer(self, *a, **k):
            raise AssertionError("pipeline must not run for a conversational turn")

    repo, condenser = _FakeRepo(), _FakeCondenser()
    router = TurnRouter(ScriptedLLM(["CONVERSATIONAL", "Hey there!"]))
    result = await run_turn(
        repo, condenser, _ExplodingPipeline(), router,
        conversation_id="c1", tenant_id="t1", access_roles=["eng"],
        text="hi there", trace_id="tr",
    )
    assert result.content == "Hey there!"
    assert result.citations == []
    assert result.confidence is None
    assert result.is_fallback is False
    assert [m["role"] for m in repo.added] == ["user", "assistant"]
    assert repo.added[1]["content"] == "Hey there!"
