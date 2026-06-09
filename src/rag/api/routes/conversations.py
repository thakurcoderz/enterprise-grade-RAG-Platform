"""Conversation endpoints: persistent, multi-turn, owner-scoped chat over the RAG corpus.

Ownership (tenant + subject) comes from the verified principal; a conversation belonging to
another user reads as 404 so existence is never leaked. Each turn condenses the follow-up
against history, then runs the standard grounded pipeline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.auth import Principal, get_current_principal
from rag.api.deps import get_condenser, get_rag_pipeline, get_session
from rag.chat.service import TurnResult, run_turn, title_for
from rag.db.conversation_repo import ConversationRepository
from rag.generation.condense import QuestionCondenser
from rag.retrieval.pipeline import RagPipeline

router = APIRouter(prefix="/conversations", tags=["conversations"])


def get_conversation_repo(session: AsyncSession = Depends(get_session)) -> ConversationRepository:
    return ConversationRepository(session)


class CreateConversationRequest(BaseModel):
    first_message: str | None = Field(
        default=None, description="Optional first user message; if present, runs one turn."
    )


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, description="The user's message for this turn.")


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=512)


class MessageOut(BaseModel):
    message_id: str | None = None
    role: str
    content: str
    citations: list[dict[str, Any]] = []
    confidence: dict[str, Any] | None = None
    is_fallback: bool = False
    created_at: datetime | None = None


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str | None
    updated_at: datetime


class ConversationList(BaseModel):
    conversations: list[ConversationSummary]


class ConversationDetail(BaseModel):
    conversation_id: str
    title: str | None
    messages: list[MessageOut]


def _msg_out(m: Any) -> MessageOut:
    return MessageOut(
        message_id=getattr(m, "message_id", None),
        role=m.role,
        content=m.content,
        citations=list(m.citations or []),
        confidence=m.confidence,
        is_fallback=bool(m.is_fallback),
        created_at=getattr(m, "created_at", None),
    )


async def _owned_or_404(
    repo: ConversationRepository, conversation_id: str, principal: Principal
) -> Any:
    conv = await repo.get(
        conversation_id, tenant_id=principal.tenant_id, user_subject=principal.subject
    )
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="conversation not found")
    return conv


@router.post("", response_model=ConversationDetail)
async def create_conversation(
    body: CreateConversationRequest,
    request: Request,
    repo: ConversationRepository = Depends(get_conversation_repo),
    condenser: QuestionCondenser = Depends(get_condenser),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession | None = Depends(get_session),
) -> ConversationDetail:
    title = title_for(body.first_message) if body.first_message else None
    conv = await repo.create(
        tenant_id=principal.tenant_id, user_subject=principal.subject, title=title
    )
    if body.first_message:
        await run_turn(
            repo, condenser, pipeline,
            conversation_id=conv.conversation_id,
            tenant_id=principal.tenant_id,
            access_roles=principal.access_roles,
            text=body.first_message,
            trace_id=getattr(request.state, "trace_id", None),
        )
    if session is not None:
        await session.commit()
    messages = await repo.messages(conv.conversation_id)
    return ConversationDetail(
        conversation_id=conv.conversation_id, title=conv.title,
        messages=[_msg_out(m) for m in messages],
    )


@router.get("", response_model=ConversationList)
async def list_conversations(
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
) -> ConversationList:
    rows = await repo.list_for(tenant_id=principal.tenant_id, user_subject=principal.subject)
    return ConversationList(
        conversations=[
            ConversationSummary(conversation_id=r.conversation_id, title=r.title,
                                updated_at=r.updated_at)
            for r in rows
        ]
    )


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
) -> ConversationDetail:
    conv = await _owned_or_404(repo, conversation_id, principal)
    messages = await repo.messages(conversation_id)
    return ConversationDetail(
        conversation_id=conv.conversation_id, title=conv.title,
        messages=[_msg_out(m) for m in messages],
    )


@router.post("/{conversation_id}/messages", response_model=MessageOut)
async def post_message(
    conversation_id: str,
    body: MessageRequest,
    request: Request,
    repo: ConversationRepository = Depends(get_conversation_repo),
    condenser: QuestionCondenser = Depends(get_condenser),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession | None = Depends(get_session),
) -> MessageOut:
    await _owned_or_404(repo, conversation_id, principal)
    result: TurnResult = await run_turn(
        repo, condenser, pipeline,
        conversation_id=conversation_id,
        tenant_id=principal.tenant_id,
        access_roles=principal.access_roles,
        text=body.text,
        trace_id=getattr(request.state, "trace_id", None),
    )
    if session is not None:
        await session.commit()
    return MessageOut(
        role=result.role, content=result.content, citations=result.citations,
        confidence=result.confidence, is_fallback=result.is_fallback,
    )


@router.patch("/{conversation_id}", status_code=204)
async def rename_conversation(
    conversation_id: str,
    body: RenameRequest,
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession | None = Depends(get_session),
) -> None:
    await _owned_or_404(repo, conversation_id, principal)
    await repo.set_title(conversation_id, body.title)
    if session is not None:
        await session.commit()


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
    principal: Principal = Depends(get_current_principal),
    session: AsyncSession | None = Depends(get_session),
) -> None:
    deleted = await repo.soft_delete(
        conversation_id, tenant_id=principal.tenant_id, user_subject=principal.subject
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="conversation not found")
    if session is not None:
        await session.commit()
