"""Tests for SQLite + FTS5 MemoryStore."""

from pathlib import Path

from plasma.memory.store import MemoryStore


def test_memory_crud_and_fts_recall(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "test.db")
    try:
        m1 = store.remember("My laptop uses an NVIDIA RTX GPU for local AI", category="hardware", tags="gpu,rtx")
        store.remember("I prefer dark cyan Iron Man UI themes", category="preference", key="theme")
        # Update existing keyed preference
        m2_updated = store.remember("I prefer obsidian cyan JARVIS themes", category="preference", key="theme")
        assert m2_updated["content"] == "I prefer obsidian cyan JARVIS themes"

        hits = store.recall("NVIDIA")
        assert len(hits) == 1
        assert hits[0]["id"] == m1["id"]

        assert store.forget(m1["id"]) is True
        assert store.recall("NVIDIA") == []
    finally:
        store.close()


def test_reminders_and_audit(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "test.db")
    try:
        r = store.add_reminder("Study CUDA memory hierarchy", due_at="tomorrow")
        assert len(store.list_reminders()) == 1
        assert store.complete_reminder(r["id"]) is True
        assert len(store.list_reminders()) == 0
        assert len(store.list_reminders(include_done=True)) == 1

        store.log_audit("get_system_status", {}, "ok", "All systems nominal")
        audit = store.get_audit_log()
        assert len(audit) == 1
        assert audit[0]["tool_name"] == "get_system_status"
    finally:
        store.close()
