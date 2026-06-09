"""Integration tests for ConversationRepository (real Postgres via testcontainers).

Each test opens its own session from ``pg_session_factory`` and uses a unique
``(tenant_id, user_subject)`` pair so tests don't collide across the shared DB.
"""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.db.conversation_repo import ConversationRepository

pytestmark = pytest.mark.integration

Factory = async_sessionmaker[AsyncSession]


async def test_create_list_get_scoped_by_owner(pg_session_factory: Factory) -> None:
    async with pg_session_factory() as session:
        repo = ConversationRepository(session)
        conv = await repo.create(tenant_id="t1", user_subject="alice_scope", title="Hi")
        await session.commit()

        listed = await repo.list_for(tenant_id="t1", user_subject="alice_scope")
        assert [c.conversation_id for c in listed] == [conv.conversation_id]
        assert await repo.list_for(tenant_id="t1", user_subject="bob_scope") == []
        assert (
            await repo.get(conv.conversation_id, tenant_id="t1", user_subject="bob_scope") is None
        )
        got = await repo.get(conv.conversation_id, tenant_id="t1", user_subject="alice_scope")
        assert got is not None and got.title == "Hi"


async def test_append_messages_increments_seq(pg_session_factory: Factory) -> None:
    async with pg_session_factory() as session:
        repo = ConversationRepository(session)
        conv = await repo.create(tenant_id="t2", user_subject="alice_msg", title=None)
        await repo.add_message(conv.conversation_id, role="user", content="q1")
        await repo.add_message(
            conv.conversation_id,
            role="assistant",
            content="a1",
            citations=[{"label": "C1"}],
            confidence={"value": 0.8},
            is_fallback=False,
        )
        await session.commit()
        msgs = await repo.messages(conv.conversation_id)
        assert [m.seq for m in msgs] == [1, 2]
        assert [m.role for m in msgs] == ["user", "assistant"]
        assert msgs[1].citations == [{"label": "C1"}]


async def test_soft_delete_hides_from_list(pg_session_factory: Factory) -> None:
    async with pg_session_factory() as session:
        repo = ConversationRepository(session)
        conv = await repo.create(tenant_id="t3", user_subject="alice_del", title=None)
        await session.commit()
        deleted = await repo.soft_delete(
            conv.conversation_id, tenant_id="t3", user_subject="alice_del"
        )
        await session.commit()
        assert deleted is True
        assert await repo.list_for(tenant_id="t3", user_subject="alice_del") == []
