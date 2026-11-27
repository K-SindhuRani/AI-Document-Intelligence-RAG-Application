"""SQLite Checkpointer for LangGraph.

Provides a persistent on-disk BaseCheckpointSaver implementation using standard SQLite.
Stores graph states, channel versions, blobs, and pending task writes across restarts.
Separated strictly from user-facing conversation history.
"""

from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, AbstractContextManager
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    WRITES_IDX_MAP,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)

logger = logging.getLogger(__name__)


class SqliteSaver(
    BaseCheckpointSaver,
    AbstractContextManager,
    AbstractAsyncContextManager,
):
    """LangGraph-compatible SQLite persistent checkpoint saver."""

    def __init__(self, db_path: str | Path):
        super().__init__()
        self.db_path = Path(db_path)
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
        """Create necessary checkpoint tables if they do not exist."""
        with self._lock:
            conn = self._get_connection()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        thread_id TEXT NOT NULL,
                        checkpoint_ns TEXT NOT NULL,
                        checkpoint_id TEXT NOT NULL,
                        parent_checkpoint_id TEXT,
                        type TEXT NOT NULL,
                        checkpoint BLOB NOT NULL,
                        metadata_type TEXT NOT NULL,
                        metadata BLOB NOT NULL,
                        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                        thread_id TEXT NOT NULL,
                        checkpoint_ns TEXT NOT NULL,
                        channel TEXT NOT NULL,
                        version TEXT NOT NULL,
                        type TEXT NOT NULL,
                        blob BLOB,
                        PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS checkpoint_writes (
                        thread_id TEXT NOT NULL,
                        checkpoint_ns TEXT NOT NULL,
                        checkpoint_id TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        idx INTEGER NOT NULL,
                        channel TEXT NOT NULL,
                        type TEXT NOT NULL,
                        blob BLOB,
                        task_path TEXT NOT NULL DEFAULT '',
                        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                    );
                    """
                )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Persist a checkpoint tuple into SQLite."""
        c = checkpoint.copy()
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        channel_values: dict[str, Any] = c.pop("channel_values", {})  # type: ignore[misc]

        with self._lock:
            conn = self._get_connection()
            with conn:
                # 1. Save new channel version blobs
                for k, v in new_versions.items():
                    if k in channel_values:
                        t, b = self.serde.dumps_typed(channel_values[k])
                    else:
                        t, b = "empty", b""

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, blob)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (thread_id, checkpoint_ns, str(k), str(v), t, b),
                    )

                # 2. Save the checkpoint record and metadata
                c_type, c_blob = self.serde.dumps_typed(c)
                meta_obj = get_checkpoint_metadata(config, metadata)
                m_type, m_blob = self.serde.dumps_typed(meta_obj)

                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        parent_checkpoint_id,
                        c_type,
                        c_blob,
                        m_type,
                        m_blob,
                    ),
                )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store task execution writes into SQLite."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        with self._lock:
            conn = self._get_connection()
            with conn:
                for idx, (channel, value) in enumerate(writes):
                    mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                    v_type, v_blob = self.serde.dumps_typed(value)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob, task_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            mapped_idx,
                            channel,
                            v_type,
                            v_blob,
                            task_path or "",
                        ),
                    )

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        """Load channel version blobs from SQLite."""
        if not versions:
            return {}

        conn = self._get_connection()
        result: dict[str, Any] = {}

        for channel, version in versions.items():
            cursor = conn.execute(
                """
                SELECT type, blob FROM checkpoint_blobs
                WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                """,
                (thread_id, checkpoint_ns, str(channel), str(version)),
            )
            row = cursor.fetchone()
            if row:
                t, b = row
                if t != "empty":
                    result[channel] = self.serde.loads_typed((t, b))
        return result

    def _ordered_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        """Retrieve and order pending writes for a checkpoint."""
        conn = self._get_connection()
        cursor = conn.execute(
            """
            SELECT task_id, channel, type, blob, task_path, idx
            FROM checkpoint_writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        )
        rows = cursor.fetchall()
        if not rows:
            return []

        # Sort with writes_sort_key
        sorted_rows = sorted(
            rows,
            key=lambda r: writes_sort_key(r[4], r[0], r[5]),
        )

        return [
            (r[0], r[1], self.serde.loads_typed((r[2], r[3])))
            for r in sorted_rows
        ]

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Fetch a checkpoint tuple by thread_id and optional checkpoint_id."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        requested_id = get_checkpoint_id(config)

        with self._lock:
            conn = self._get_connection()

            if requested_id:
                cursor = conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, str(requested_id)),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                )

            row = cursor.fetchone()
            if not row:
                return None

            c_id, parent_c_id, c_type, c_blob, m_type, m_blob = row

            checkpoint_obj: Checkpoint = self.serde.loads_typed((c_type, c_blob))
            metadata_obj = self.serde.loads_typed((m_type, m_blob))

            channel_values = self._load_blobs(
                thread_id,
                checkpoint_ns,
                checkpoint_obj.get("channel_versions", {}),
            )
            checkpoint_obj["channel_values"] = channel_values

            pending_writes = self._ordered_writes(thread_id, checkpoint_ns, c_id)

            parent_config: Optional[RunnableConfig] = (
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_c_id,
                    }
                }
                if parent_c_id
                else None
            )

            return CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": c_id,
                    }
                },
                checkpoint=checkpoint_obj,
                metadata=metadata_obj,
                parent_config=parent_config,
                pending_writes=pending_writes,
            )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints matching the criteria."""
        thread_id = str(config["configurable"]["thread_id"]) if config else None
        checkpoint_ns = (
            str(config["configurable"].get("checkpoint_ns", "")) if config else None
        )
        before_id = get_checkpoint_id(before) if before else None

        query = "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata FROM checkpoints WHERE 1=1"
        params: list[Any] = []

        if thread_id is not None:
            query += " AND thread_id = ?"
            params.append(thread_id)
        if checkpoint_ns is not None:
            query += " AND checkpoint_ns = ?"
            params.append(checkpoint_ns)
        if before_id:
            query += " AND checkpoint_id < ?"
            params.append(str(before_id))

        query += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"

        with self._lock:
            conn = self._get_connection()
            cursor = conn.execute(query, tuple(params))
            rows = cursor.fetchall()

        for row in rows:
            t_id, c_ns, c_id, parent_c_id, c_type, c_blob, m_type, m_blob = row
            metadata = self.serde.loads_typed((m_type, m_blob))

            if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                continue

            checkpoint_obj: Checkpoint = self.serde.loads_typed((c_type, c_blob))
            channel_values = self._load_blobs(
                t_id, c_ns, checkpoint_obj.get("channel_versions", {})
            )
            checkpoint_obj["channel_values"] = channel_values
            pending_writes = self._ordered_writes(t_id, c_ns, c_id)

            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": t_id,
                        "checkpoint_ns": c_ns,
                        "checkpoint_id": c_id,
                    }
                },
                checkpoint=checkpoint_obj,
                metadata=metadata,
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": t_id,
                            "checkpoint_ns": c_ns,
                            "checkpoint_id": parent_c_id,
                        }
                    }
                    if parent_c_id
                    else None
                ),
                pending_writes=pending_writes,
            )

    def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints, blobs, and writes for a given thread_id."""
        with self._lock:
            conn = self._get_connection()
            with conn:
                conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (str(thread_id),))
                conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (str(thread_id),))
                conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (str(thread_id),))

    # Async implementations delegating to sync
    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return self.get_tuple(config)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)

    def close(self) -> None:
        """Close database connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "SqliteSaver":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    async def __aenter__(self) -> "SqliteSaver":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
