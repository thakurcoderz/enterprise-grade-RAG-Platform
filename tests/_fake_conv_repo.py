"""In-memory ConversationRepository for hermetic route tests (no DB)."""

import datetime
import uuid

from rag.api.deps import get_session
from rag.api.routes import conversations as conv_routes


class _Conv:
    def __init__(self, cid, tenant_id, user_subject, title):
        self.conversation_id, self.tenant_id = cid, tenant_id
        self.user_subject, self.title = user_subject, title
        self.deleted_at = None
        now = datetime.datetime.now(datetime.UTC)
        self.created_at = self.updated_at = now


class _Msg:
    def __init__(self, mid, seq, role, content, citations, confidence, is_fallback):
        self.message_id, self.seq, self.role, self.content = mid, seq, role, content
        self.citations, self.confidence, self.is_fallback = citations, confidence, is_fallback
        self.created_at = datetime.datetime.now(datetime.UTC)


class FakeConversationRepository:
    _store: dict = {}
    _msgs: dict = {}

    def __init__(self, *_args, **_kwargs):
        pass

    async def create(self, *, tenant_id, user_subject, title):
        cid = uuid.uuid4().hex[:32]
        self._store[cid] = _Conv(cid, tenant_id, user_subject, title)
        self._msgs[cid] = []
        return self._store[cid]

    async def get(self, conversation_id, *, tenant_id, user_subject):
        c = self._store.get(conversation_id)
        if c and c.tenant_id == tenant_id and c.user_subject == user_subject and not c.deleted_at:
            return c
        return None

    async def list_for(self, *, tenant_id, user_subject):
        return [c for c in self._store.values()
                if c.tenant_id == tenant_id and c.user_subject == user_subject and not c.deleted_at]

    async def messages(self, conversation_id):
        return list(self._msgs.get(conversation_id, []))

    async def add_message(self, conversation_id, *, role, content, citations=None,
                          confidence=None, is_fallback=False):
        seq = len(self._msgs[conversation_id]) + 1
        m = _Msg(
            uuid.uuid4().hex[:32], seq, role, content, citations or [], confidence, is_fallback
        )
        self._msgs[conversation_id].append(m)
        return m

    async def set_title(self, conversation_id, title):
        self._store[conversation_id].title = title

    async def soft_delete(self, conversation_id, *, tenant_id, user_subject):
        c = await self.get(conversation_id, tenant_id=tenant_id, user_subject=user_subject)
        if not c:
            return False
        c.deleted_at = True
        return True


def install_fake_conversation_repo(app):
    FakeConversationRepository._store = {}
    FakeConversationRepository._msgs = {}
    app.dependency_overrides[conv_routes.get_conversation_repo] = (
        lambda: FakeConversationRepository()
    )
    # get_session is an async-generator dependency; override it to resolve to None so the
    # routes' `if session is not None` guard skips commits in tests.
    app.dependency_overrides[get_session] = lambda: None
