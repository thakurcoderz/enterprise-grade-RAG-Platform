from rag.db.models import ConversationRow, MessageRow


def test_conversation_table_shape():
    cols = ConversationRow.__table__.columns
    assert ConversationRow.__tablename__ == "conversations"
    assert {"conversation_id", "tenant_id", "user_subject", "title",
            "created_at", "updated_at", "deleted_at"} <= set(cols.keys())
    assert "conversation_id" in [c.name for c in cols if c.primary_key]


def test_message_table_shape():
    cols = MessageRow.__table__.columns
    assert MessageRow.__tablename__ == "conversation_messages"
    assert {"message_id", "conversation_id", "seq", "role", "content",
            "citations", "confidence", "is_fallback", "created_at"} <= set(cols.keys())
