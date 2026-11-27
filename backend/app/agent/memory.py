"""Application Conversation History & Session Store.

Manages user-facing multi-turn dialogue sessions and message history in SQLite.
Strictly separated from LangGraph internal execution checkpoints.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.app.config import get_settings, Settings

logger = logging.getLogger(__name__)


class ChatMessageRecord(BaseModel):
    """Stored conversation message."""

    id: Optional[int] = None
    conversation_id: str
    role: str  # "user" | "assistant" | "system"
    content: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str


class ConversationSession(BaseModel):
    """Conversation session metadata."""

    id: str
    document_id: Optional[str] = None
    user_id: Optional[str] = "default_user"  # Ready for multi-tenant auth in future phases
    created_at: str
    updated_at: str
    message_count: int = 0


class ConversationStore:
    """Persistent SQLite store for multi-turn conversation dialogue and session management."""

    def __init__(self, db_path: Optional[Path] = None, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.db_path = Path(db_path or self.settings.conversation_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=30.0,
            )
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
        return self._conn

    def _init_db(self) -> None:
        """Create tables for conversations and messages."""
        with self._lock:
            conn = self._get_connection()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        document_id TEXT,
                        user_id TEXT NOT NULL DEFAULT 'default_user',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        citations_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_messages_conv_id ON messages(conversation_id);
                    """
                )

    def get_or_create_conversation(
        self,
        conversation_id: str,
        document_id: Optional[str] = None,
        user_id: Optional[str] = "default_user",
    ) -> ConversationSession:
        """Retrieve existing conversation session or initialize a new one."""
        clean_id = conversation_id.strip()
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            conn = self._get_connection()
            cursor = conn.execute(
                "SELECT id, document_id, user_id, created_at, updated_at FROM conversations WHERE id = ?",
                (clean_id,),
            )
            row = cursor.fetchone()
            if row:
                c_id, doc_id, u_id, c_at, u_at = row
                # Update document_id if provided and not previously set
                if document_id and not doc_id:
                    with conn:
                        conn.execute(
                            "UPDATE conversations SET document_id = ?, updated_at = ? WHERE id = ?",
                            (document_id, now_iso, clean_id),
                        )
                    doc_id = document_id

                count_cur = conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                    (clean_id,),
                )
                count = count_cur.fetchone()[0]

                return ConversationSession(
                    id=c_id,
                    document_id=doc_id,
                    user_id=u_id,
                    created_at=c_at,
                    updated_at=u_at,
                    message_count=count,
                )

            # Insert new conversation
            with conn:
                conn.execute(
                    """
                    INSERT INTO conversations (id, document_id, user_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (clean_id, document_id, user_id or "default_user", now_iso, now_iso),
                )

        return ConversationSession(
            id=clean_id,
            document_id=document_id,
            user_id=user_id or "default_user",
            created_at=now_iso,
            updated_at=now_iso,
            message_count=0,
        )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
    ) -> ChatMessageRecord:
        """Append a message turn to the conversation history."""
        clean_id = conversation_id.strip()
        citations_json = json.dumps(citations or [])
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            conn = self._get_connection()
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO messages (conversation_id, role, content, citations_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (clean_id, role, content, citations_json, now_iso),
                )
                msg_id = cursor.lastrowid
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now_iso, clean_id),
                )

        return ChatMessageRecord(
            id=msg_id,
            conversation_id=clean_id,
            role=role,
            content=content,
            citations=citations or [],
            created_at=now_iso,
        )

    def get_history(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
    ) -> List[ChatMessageRecord]:
        """Fetch chronological message history for a conversation, optionally limited to recent N turns."""
        clean_id = conversation_id.strip()

        with self._lock:
            conn = self._get_connection()
            if limit:
                cursor = conn.execute(
                    """
                    SELECT id, conversation_id, role, content, citations_json, created_at
                    FROM (
                        SELECT id, conversation_id, role, content, citations_json, created_at
                        FROM messages
                        WHERE conversation_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    ) ORDER BY id ASC
                    """,
                    (clean_id, int(limit)),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT id, conversation_id, role, content, citations_json, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id ASC
                    """,
                    (clean_id,),
                )
            rows = cursor.fetchall()

        records: List[ChatMessageRecord] = []
        for row in rows:
            m_id, c_id, role, content, cit_json, c_at = row
            try:
                cits = json.loads(cit_json)
            except Exception:
                cits = []
            records.append(
                ChatMessageRecord(
                    id=m_id,
                    conversation_id=c_id,
                    role=role,
                    content=content,
                    citations=cits,
                    created_at=c_at,
                )
            )
        return records

    def delete_conversation(self, conversation_id: str) -> bool:
        """Completely remove conversation and its message history from store."""
        clean_id = conversation_id.strip()
        with self._lock:
            conn = self._get_connection()
            with conn:
                cursor = conn.execute(
                    "DELETE FROM conversations WHERE id = ?",
                    (clean_id,),
                )
                conn.execute(
                    "DELETE FROM messages WHERE conversation_id = ?",
                    (clean_id,),
                )
                return cursor.rowcount > 0

    def close(self) -> None:
        """Close connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def get_conversation_store() -> ConversationStore:
    """Dependency injection provider for ConversationStore."""
    return ConversationStore()
