from rag.generation.condense import QuestionCondenser


class _FakeLLM:
    def __init__(self, reply: str = "standalone?", boom: bool = False):
        self.reply, self.boom, self.calls = reply, boom, 0

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        self.calls += 1
        if self.boom:
            raise RuntimeError("provider down")
        return self.reply


async def test_no_history_returns_question_verbatim_without_llm():
    llm = _FakeLLM()
    c = QuestionCondenser(llm)
    assert await c.condense([], "What is the refund policy?") == "What is the refund policy?"
    assert llm.calls == 0


async def test_with_history_rewrites_via_llm():
    llm = _FakeLLM(reply="refund policy for digital goods")
    c = QuestionCondenser(llm)
    out = await c.condense(
        [("user", "What is the refund policy?"), ("assistant", "...")],
        "and for digital goods?",
    )
    assert out == "refund policy for digital goods"
    assert llm.calls == 1


async def test_provider_error_falls_back_to_raw_question():
    llm = _FakeLLM(boom=True)
    c = QuestionCondenser(llm)
    out = await c.condense([("user", "a"), ("assistant", "b")], "and then?")
    assert out == "and then?"
