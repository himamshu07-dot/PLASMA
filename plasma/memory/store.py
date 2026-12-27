"""SQLite + FTS5 persistent long-term memory, reminders, chat logs, and audit trail."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class MemoryStore:
    """Thread-safe local memory engine backed by SQLite and FTS5 full-text search."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'fact',
                    key TEXT,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    importance INTEGER NOT NULL DEFAULT 3,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    content,
                    category,
                    key,
                    tags,
                    content='memories',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, content, category, key, tags)
                    VALUES (new.id, new.content, new.category, COALESCE(new.key, ''), new.tags);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, category, key, tags)
                    VALUES ('delete', old.id, old.content, old.category, COALESCE(old.key, ''), old.tags);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, category, key, tags)
                    VALUES ('delete', old.id, old.content, old.category, COALESCE(old.key, ''), old.tags);
                    INSERT INTO memories_fts(rowid, content, category, key, tags)
                    VALUES (new.id, new.content, new.category, COALESCE(new.key, ''), new.tags);
                END;

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    due_at TEXT,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_preview TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Long-term memories (facts, preferences, projects, notes)
    # ------------------------------------------------------------------
    def remember(
        self,
        content: str,
        category: str = "fact",
        key: str | None = None,
        tags: list[str] | str = "",
        importance: int = 3,
    ) -> dict[str, Any]:
        now = time.time()
        tags_str = ",".join(t.strip() for t in tags) if isinstance(tags, list) else tags.strip()
        importance = max(1, min(5, int(importance)))
        clean_content = content.strip()

        with self._lock, self._conn:
            if key:
                existing = self._conn.execute(
                    "SELECT id FROM memories WHERE category = ? AND key = ?",
                    (category, key),
                ).fetchone()
                if existing:
                    self._conn.execute(
                        """
                        UPDATE memories
                        SET content = ?, tags = ?, importance = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (clean_content, tags_str, importance, now, existing["id"]),
                    )
                    row = self._conn.execute(
                        "SELECT * FROM memories WHERE id = ?", (existing["id"],)
                    ).fetchone()
                    return dict(row)

            cur = self._conn.execute(
                """
                INSERT INTO memories (category, key, content, tags, importance, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (category, key, clean_content, tags_str, importance, now, now),
            )
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return dict(row)

    def recall(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Search memories using FTS5 with a LIKE fallback for punctuation/short queries."""
        q = query.strip()
        if not q:
            return self.list_memories(limit=limit)

        # Build safe FTS5 prefix query from alphanumeric tokens
        tokens = [t for t in "".join(ch if ch.isalnum() else " " for ch in q).split() if t]
        with self._lock:
            if tokens:
                fts_query = " OR ".join(f'"{t}"*' for t in tokens)
                try:
                    rows = self._conn.execute(
                        """
                        SELECT m.*, bm25(memories_fts) AS score
                        FROM memories_fts
                        JOIN memories m ON m.id = memories_fts.rowid
                        WHERE memories_fts MATCH ?
                        ORDER BY score ASC, m.importance DESC, m.updated_at DESC
                        LIMIT ?
                        """,
                        (fts_query, limit),
                    ).fetchall()
                    if rows:
                        return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass

            like = f"%{q}%"
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE content LIKE ? OR tags LIKE ? OR COALESCE(key, '') LIKE ?
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
                """,
                (like, like, like, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_memories(self, category: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if category:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories WHERE category = ?
                    ORDER BY importance DESC, updated_at DESC LIMIT ?
                    """,
                    (category, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    ORDER BY importance DESC, updated_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def forget(self, memory_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (int(memory_id),))
            return cur.rowcount > 0

    def memory_context(self, query: str = "", max_items: int = 8) -> str:
        """Build a concise memory block to inject into LLM system prompts."""
        items = self.recall(query, limit=max_items) if query else self.list_memories(limit=max_items)
        if not items:
            return "No saved long-term memories yet."
        lines = [f"- [{m['category']}] {m['content']}" for m in items]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Reminders / Tasks
    # ------------------------------------------------------------------
    def add_reminder(self, text: str, due_at: str | None = None) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO reminders (text, due_at, done, created_at) VALUES (?, ?, 0, ?)",
                (text.strip(), due_at, now),
            )
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return dict(row)

    def list_reminders(self, include_done: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if include_done:
                rows = self._conn.execute(
                    "SELECT * FROM reminders ORDER BY done ASC, id DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE done = 0 ORDER BY id DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def complete_reminder(self, reminder_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET done = 1 WHERE id = ?", (int(reminder_id),)
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Conversation history
    # ------------------------------------------------------------------
    def add_message(
        self,
        role: str,
        content: str,
        session_id: str = "default",
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        tc_json = json.dumps(tool_calls) if tool_calls else None
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, tc_json, now),
            )
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return dict(row)

    def get_recent_messages(
        self, session_id: str = "default", limit: int = 20
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE session_id = ?
                    ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                if item.get("tool_calls_json"):
                    try:
                        item["tool_calls"] = json.loads(item["tool_calls_json"])
                    except json.JSONDecodeError:
                        item["tool_calls"] = []
                result.append(item)
            return result

    def clear_session(self, session_id: str = "default") -> int:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            return cur.rowcount

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------
    def log_audit(
        self, tool_name: str, args: dict[str, Any], status: str, result_preview: str
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_log (tool_name, args_json, status, result_preview, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tool_name, json.dumps(args)[:2000], status, result_preview[:1000], now),
            )

    def get_audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "memories": self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
                "reminders_open": self._conn.execute(
                    "SELECT COUNT(*) FROM reminders WHERE done = 0"
                ).fetchone()[0],
                "messages": self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
                "audit_entries": self._conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0],
            }
