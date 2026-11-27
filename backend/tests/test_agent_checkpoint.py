"""Unit Tests for LangGraph SQLite Checkpointer."""

import pytest
from backend.app.agent.checkpoint import SqliteSaver


def test_sqlite_saver_put_and_get_tuple(tmp_path):
    """Verify storing and retrieving a checkpoint tuple from SQLite."""
    db_file = tmp_path / "test_checkpoints.db"
    saver = SqliteSaver(db_file)

    config = {
        "configurable": {
            "thread_id": "thread-1",
            "checkpoint_ns": "",
        }
    }
    checkpoint = {
        "v": 1,
        "id": "chk-001",
        "channel_values": {"agent_state": "init_val"},
        "channel_versions": {"agent_state": 1},
        "ts": "2026-01-01T00:00:00Z",
    }
    metadata = {"step": 1, "user_id": "u1"}
    new_versions = {"agent_state": 1}

    res_config = saver.put(config, checkpoint, metadata, new_versions)
    assert res_config["configurable"]["checkpoint_id"] == "chk-001"

    # Retrieve checkpoint
    retrieved = saver.get_tuple(config)
    assert retrieved is not None
    assert retrieved.checkpoint["id"] == "chk-001"
    assert retrieved.checkpoint["channel_values"]["agent_state"] == "init_val"
    assert retrieved.metadata["step"] == 1

    saver.close()


def test_sqlite_saver_restart_persistence(tmp_path):
    """Verify checkpoints survive database connection close and reopen (restart simulation)."""
    db_file = tmp_path / "restart_test.db"

    # Step 1: Write checkpoint and close connection
    saver1 = SqliteSaver(db_file)
    config = {"configurable": {"thread_id": "thread-persistent", "checkpoint_ns": ""}}
    saver1.put(
        config=config,
        checkpoint={
            "v": 1,
            "id": "chk-persisted",
            "channel_values": {"count": 42},
            "channel_versions": {"count": 1},
        },
        metadata={"step": 2},
        new_versions={"count": 1},
    )
    saver1.close()

    # Step 2: Open fresh instance on same DB file and retrieve
    saver2 = SqliteSaver(db_file)
    retrieved = saver2.get_tuple(config)
    assert retrieved is not None
    assert retrieved.checkpoint["id"] == "chk-persisted"
    assert retrieved.checkpoint["channel_values"]["count"] == 42
    saver2.close()


def test_sqlite_saver_thread_isolation_and_delete(tmp_path):
    """Verify thread checkpoints are isolated and deleted cleanly."""
    db_file = tmp_path / "isolation_test.db"
    saver = SqliteSaver(db_file)

    c1 = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    c2 = {"configurable": {"thread_id": "t2", "checkpoint_ns": ""}}

    saver.put(c1, {"v": 1, "id": "chk-t1", "channel_values": {"x": 1}, "channel_versions": {"x": 1}}, {}, {"x": 1})
    saver.put(c2, {"v": 1, "id": "chk-t2", "channel_values": {"x": 2}, "channel_versions": {"x": 1}}, {}, {"x": 1})

    # Assert isolation
    r1 = saver.get_tuple(c1)
    r2 = saver.get_tuple(c2)
    assert r1.checkpoint["channel_values"]["x"] == 1
    assert r2.checkpoint["channel_values"]["x"] == 2

    # Delete thread 1
    saver.delete_thread("t1")
    assert saver.get_tuple(c1) is None
    assert saver.get_tuple(c2) is not None

    saver.close()


def test_sqlite_saver_pending_writes(tmp_path):
    """Verify task execution writes are stored and retrieved in proper order."""
    db_file = tmp_path / "writes_test.db"
    saver = SqliteSaver(db_file)

    config = {"configurable": {"thread_id": "t-writes", "checkpoint_ns": "", "checkpoint_id": "c-001"}}
    saver.put(
        config=config,
        checkpoint={"v": 1, "id": "c-001", "channel_values": {}, "channel_versions": {}},
        metadata={},
        new_versions={},
    )

    saver.put_writes(
        config=config,
        writes=[("output_channel", "value_1"), ("status_channel", "done")],
        task_id="task-A",
        task_path="main/node_1",
    )

    retrieved = saver.get_tuple(config)
    assert retrieved is not None
    assert len(retrieved.pending_writes) == 2
    task_id, channel, val = retrieved.pending_writes[0]
    assert task_id == "task-A"
    assert channel == "output_channel"
    assert val == "value_1"

    saver.close()
