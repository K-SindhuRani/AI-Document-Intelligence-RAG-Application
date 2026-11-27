"""Unit Tests for Application Conversation History Store."""

import pytest
from backend.app.agent.memory import ConversationStore


def test_conversation_store_create_and_get_session(tmp_path):
    """Verify creating and retrieving conversation sessions."""
    db_file = tmp_path / "conv_test.db"
    store = ConversationStore(db_path=db_file)

    session = store.get_or_create_conversation(
        conversation_id="conv-123",
        document_id="doc-456",
        user_id="alice",
    )
    assert session.id == "conv-123"
    assert session.document_id == "doc-456"
    assert session.user_id == "alice"
    assert session.message_count == 0

    # Retrieve existing session
    session_again = store.get_or_create_conversation(conversation_id="conv-123")
    assert session_again.document_id == "doc-456"

    store.close()


def test_conversation_store_add_and_retrieve_messages(tmp_path):
    """Verify appending message turns and reading history in order."""
    db_file = tmp_path / "msg_test.db"
    store = ConversationStore(db_path=db_file)

    store.get_or_create_conversation("conv-abc")
    store.add_message("conv-abc", role="user", content="Hello!")
    store.add_message(
        "conv-abc",
        role="assistant",
        content="Hi there! [Doc: a.pdf, Page 1]",
        citations=[{"chunk_id": "c1", "page_number": 1}],
    )
    store.add_message("conv-abc", role="user", content="Tell me more.")

    history = store.get_history("conv-abc")
    assert len(history) == 3
    assert history[0].role == "user"
    assert history[0].content == "Hello!"
    assert history[1].role == "assistant"
    assert len(history[1].citations) == 1
    assert history[1].citations[0]["chunk_id"] == "c1"
    assert history[2].role == "user"
    assert history[2].content == "Tell me more."

    # Test turn limit (recent 2 turns)
    recent = store.get_history("conv-abc", limit=2)
    assert len(recent) == 2
    assert recent[0].role == "assistant"
    assert recent[1].role == "user"

    store.close()


def test_conversation_isolation(tmp_path):
    """Verify strict isolation between separate conversation IDs."""
    db_file = tmp_path / "isolation_test.db"
    store = ConversationStore(db_path=db_file)

    store.get_or_create_conversation("session-A")
    store.get_or_create_conversation("session-B")

    store.add_message("session-A", role="user", content="Confidential data for A")
    store.add_message("session-B", role="user", content="Public data for B")

    hist_a = store.get_history("session-A")
    hist_b = store.get_history("session-B")

    assert len(hist_a) == 1
    assert hist_a[0].content == "Confidential data for A"

    assert len(hist_b) == 1
    assert hist_b[0].content == "Public data for B"

    store.close()


def test_conversation_restart_persistence(tmp_path):
    """Verify conversation data survives instance shutdown and reload."""
    db_file = tmp_path / "restart_conv.db"

    store1 = ConversationStore(db_path=db_file)
    store1.get_or_create_conversation("session-persisted", document_id="doc-999")
    store1.add_message("session-persisted", role="user", content="Message before restart")
    store1.close()

    # Reopen fresh instance
    store2 = ConversationStore(db_path=db_file)
    history = store2.get_history("session-persisted")
    assert len(history) == 1
    assert history[0].content == "Message before restart"

    session = store2.get_or_create_conversation("session-persisted")
    assert session.document_id == "doc-999"
    assert session.message_count == 1
    store2.close()


def test_conversation_deletion(tmp_path):
    """Verify deleting conversation wipes session and message records."""
    db_file = tmp_path / "delete_test.db"
    store = ConversationStore(db_path=db_file)

    store.get_or_create_conversation("to-delete")
    store.add_message("to-delete", role="user", content="Temporary message")

    assert len(store.get_history("to-delete")) == 1

    deleted = store.delete_conversation("to-delete")
    assert deleted is True
    assert len(store.get_history("to-delete")) == 0

    # Second delete returns False
    assert store.delete_conversation("to-delete") is False
    store.close()
