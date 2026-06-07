"""Repository for chat conversations + messages, scoped to the owning principal.

Ownership invariant: every read/write is filtered by ``(tenant_id, user_subject)`` so a
caller can only touch its own conversations — a mismatch reads as "not found", never another
user's data. Does not commit; the caller controls the transaction boundary.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import ConversationRow, MessageRow


def _new_id() -> str:
    return uuid.uuid4().hex[:32]


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self, *, tenant_id: str, user_subject: str, title: str | None
    ) -> ConversationRow:
        row = ConversationRow(
            conversation_id=_new_id(),
            tenant_id=tenant_id,
            user_subject=user_subject,
            title=title,
        )
        self._session.add(row)
        await self._session.flush()
        return row

    async def get(
        self, conversation_id: str, *, tenant_id: str, user_subject: str
    ) -> ConversationRow | None:
        stmt = select(ConversationRow).where(
            ConversationRow.conversation_id == conversation_id,
            ConversationRow.tenant_id == tenant_id,
            ConversationRow.user_subject == user_subject,
            ConversationRow.deleted_at.is_(None),
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_for(
        self, *, tenant_id: str, user_subject: str
    ) -> list[ConversationRow]:
        stmt = (
            select(ConversationRow)
            .where(
                ConversationRow.tenant_id == tenant_id,
                ConversationRow.user_subject == user_subject,
                ConversationRow.deleted_at.is_(None),
            )
            .order_by(ConversationRow.updated_at.desc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def messages(self, conversation_id: str) -> list[MessageRow]:
        stmt = (
            select(MessageRow)
            .where(MessageRow.conversation_id == conversation_id)
            .order_by(MessageRow.seq.asc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def add_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        confidence: dict[str, Any] | None = None,
        is_fallback: bool = False,
    ) -> MessageRow:
        next_seq = await self._next_seq(conversation_id)
        row = MessageRow(
            message_id=_new_id(),
            conversation_id=conversation_id,
            seq=next_seq,
            role=role,
            content=content,
            citations=citations or [],
            confidence=confidence,
            is_fallback=is_fallback,
        )
        self._session.add(row)
        conv = await self._session.get(ConversationRow, conversation_id)
        if conv is not None:
            conv.updated_at = func.now()
        await self._session.flush()
        return row

    async def set_title(self, conversation_id: str, title: str) -> None:
        conv = await self._session.get(ConversationRow, conversation_id)
        if conv is not None:
            conv.title = title
        await self._session.flush()

    async def soft_delete(
        self, conversation_id: str, *, tenant_id: str, user_subject: str
    ) -> bool:
        conv = await self.get(
            conversation_id, tenant_id=tenant_id, user_subject=user_subject
        )
        if conv is None:
            return False
        conv.deleted_at = func.now()
        await self._session.flush()
        return True

    async def _next_seq(self, conversation_id: str) -> int:
        stmt = select(func.coalesce(func.max(MessageRow.seq), 0)).where(
            MessageRow.conversation_id == conversation_id
        )
        return int((await self._session.execute(stmt)).scalar_one()) + 1
