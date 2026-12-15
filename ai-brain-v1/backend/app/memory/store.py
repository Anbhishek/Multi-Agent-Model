from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import json
import sqlite3
import threading
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import get_llm


class ExtractedMemoryItem(BaseModel):
    category: str = Field(description="One of: preference, profile, project, goal, fact")
    fact: str = Field(description="Concise durable statement about the user or their project.")


class MemoryExtraction(BaseModel):
    memories: list[ExtractedMemoryItem] = Field(default_factory=list, max_length=4)


class MemoryStore:
    """Persistent SQLite storage for conversation sessions, messages, and long-term user memory."""

    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = settings.resolved_memory_db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    owner_role TEXT NOT NULL DEFAULT 'user',
                    owner_user_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "owner_role" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN owner_role TEXT NOT NULL DEFAULT 'admin'")
            if "owner_user_id" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN owner_user_id TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                UPDATE sessions SET owner_user_id =
                    CASE WHEN owner_role = 'admin' THEN 'admin' ELSE 'legacy-user' END
                WHERE owner_user_id = ''
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    route TEXT NOT NULL DEFAULT '',
                    agents_used_json TEXT NOT NULL DEFAULT '[]',
                    execution_mode TEXT NOT NULL DEFAULT '',
                    routing_reason TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                )
                """
            )
            memory_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(user_memories)").fetchall()
            }
            if memory_cols and "owner_user_id" not in memory_cols:
                conn.execute("ALTER TABLE user_memories RENAME TO legacy_user_memories")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL DEFAULT 'admin',
                    source_session_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            if memory_cols and "owner_user_id" not in memory_cols:
                conn.execute(
                    """
                    INSERT INTO user_memories
                    (id, category, fact, owner_user_id, source_session_id, created_at, updated_at)
                    SELECT id, category, fact, 'admin', source_session_id, created_at, updated_at
                    FROM legacy_user_memories
                    """
                )
                conn.execute("DROP TABLE legacy_user_memories")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_uri TEXT NOT NULL DEFAULT '',
                    chunks INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def ensure_session(
        self,
        session_id: str | None = None,
        title: str = "New Chat",
        *,
        owner_role: str = "user",
        owner_user_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or str(uuid4())
        owner_id = owner_user_id or ("admin" if owner_role == "admin" else "legacy-user")
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row is not None:
                existing = dict(row)
                if owner_role == "admin" or existing.get("owner_user_id") == owner_id:
                    return existing
                raise PermissionError("This conversation belongs to another account.")
            conn.execute(
                "INSERT INTO sessions (id, title, owner_role, owner_user_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sid, title[:80], owner_role, owner_id, now, now),
            )
            conn.commit()
            return {
                "id": sid,
                "title": title[:80],
                "owner_role": owner_role,
                "owner_user_id": owner_id,
                "created_at": now,
                "updated_at": now,
            }

    def list_sessions(self, limit: int = 30, *, owner_user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            owner_filter = "WHERE s.owner_user_id = ?" if owner_user_id else ""
            rows = conn.execute(
                f"""
                SELECT s.id, s.title, s.owner_role, s.owner_user_id,
                       u.username AS owner_username, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                FROM sessions s
                LEFT JOIN users u ON u.id = s.owner_user_id
                {owner_filter}
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (owner_user_id, limit) if owner_user_id else (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_messages(self, session_id: str, limit: int = 60) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, route, agents_used_json,
                       execution_mode, routing_reason, sources_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append({
                "id": row["id"],
                "session_id": row["session_id"],
                "role": row["role"],
                "content": row["content"],
                "route": row["route"],
                "agents_used": json.loads(row["agents_used_json"] or "[]"),
                "execution_mode": row["execution_mode"],
                "routing_reason": row["routing_reason"],
                "sources": json.loads(row["sources_json"] or "[]"),
                "created_at": row["created_at"],
            })
        return results

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()

    def add_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        route: str = "",
        agents_used: list[str] | None = None,
        execution_mode: str = "",
        routing_reason: str = "",
        sources: list[dict] | None = None,
        owner_user_id: str | None = None,
        owner_role: str = "user",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        msg_id = str(uuid4())
        if owner_user_id:
            self.ensure_session(
                session_id, owner_role=owner_role, owner_user_id=owner_user_id
            )
        else:
            self.ensure_session(session_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, session_id, role, content, route, agents_used_json,
                    execution_mode, routing_reason, sources_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    session_id,
                    role,
                    content,
                    route,
                    json.dumps(agents_used or []),
                    execution_mode,
                    routing_reason,
                    json.dumps(sources or []),
                    now,
                ),
            )
            if role == "user":
                count = conn.execute(
                    "SELECT COUNT(*) AS c FROM messages WHERE session_id = ? AND role = 'user'",
                    (session_id,),
                ).fetchone()["c"]
                if count <= 1:
                    title = content.strip().replace("\n", " ")[:56] or "New Chat"
                    conn.execute(
                        "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                        (title, now, session_id),
                    )
                else:
                    conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            else:
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            conn.commit()
        return {"id": msg_id, "session_id": session_id, "role": role, "created_at": now}

    def list_memories(self, limit: int = 50, *, owner_user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            owner_filter = "WHERE m.owner_user_id = ?" if owner_user_id else ""
            rows = conn.execute(
                f"""
                SELECT m.id, m.category, m.fact, m.owner_user_id, u.username AS owner_username,
                       m.source_session_id, m.created_at, m.updated_at
                FROM user_memories m LEFT JOIN users u ON u.id = m.owner_user_id
                {owner_filter} ORDER BY m.updated_at DESC LIMIT ?
                """,
                (owner_user_id, limit) if owner_user_id else (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_memory(
        self, category: str, fact: str, source_session_id: str = "", *, owner_user_id: str = "admin"
    ) -> dict[str, Any] | None:
        clean_fact = fact.strip()
        if len(clean_fact) < 6:
            return None
        now = datetime.now(timezone.utc).isoformat()
        mem_id = str(uuid4())
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM user_memories WHERE owner_user_id = ? AND fact = ?",
                (owner_user_id, clean_fact[:280]),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE user_memories SET category = ?, updated_at = ? WHERE id = ?",
                    (category.strip().lower() or "fact", now, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO user_memories
                    (id, category, fact, owner_user_id, source_session_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mem_id,
                        category.strip().lower() or "fact",
                        clean_fact[:280],
                        owner_user_id,
                        source_session_id,
                        now,
                        now,
                    ),
                )
            conn.commit()
        return {"id": mem_id, "category": category, "fact": clean_fact}

    def delete_memory(self, memory_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM user_memories WHERE id = ?", (memory_id,))
            conn.commit()

    def build_memory_context(
        self,
        session_id: str,
        max_history: int = 8,
        max_memories: int = 10,
        *,
        include_long_term: bool = True,
        owner_user_id: str = "admin",
    ) -> str:
        history = self.get_session_messages(session_id, limit=30)[-max_history:]
        memories = (
            self.list_memories(limit=max_memories, owner_user_id=owner_user_id)
            if include_long_term
            else []
        )

        parts: list[str] = []
        if memories:
            mem_lines = "\n".join(f"- [{m['category']}] {m['fact']}" for m in memories)
            parts.append(f"LONG-TERM USER MEMORY:\n{mem_lines}")
        if history:
            hist_lines = "\n".join(
                f"{m['role'].upper()}: {m['content'][:500]}" for m in history
            )
            parts.append(f"RECENT CONVERSATION HISTORY:\n{hist_lines}")
        return "\n\n".join(parts)

    async def extract_and_save_memories(
        self, session_id: str, user_message: str, assistant_answer: str, *, owner_user_id: str = "admin"
    ) -> list[dict]:
        """Extract durable user preferences, profile facts, or project goals into SQLite."""
        prompt = (
            "Extract ONLY durable long-term facts about the user (preferences, identity, location, "
            "skills, or ongoing projects) from this turn. Return an empty list for ordinary Q&A.\n\n"
            f"USER: {user_message[:1200]}\n"
            f"ASSISTANT: {assistant_answer[:800]}"
        )
        saved: list[dict] = []
        try:
            extractor = get_llm().with_structured_output(MemoryExtraction)
            result = await extractor.ainvoke(prompt)
            for item in result.memories[:4]:
                res = self.upsert_memory(
                    item.category, item.fact, source_session_id=session_id, owner_user_id=owner_user_id
                )
                if res:
                    saved.append(res)
        except Exception:
            pass
        return saved

    def record_document(self, document: dict[str, Any], owner_user_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (doc_id, owner_user_id, title, source_type, source_uri, chunks, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document["doc_id"],
                    owner_user_id,
                    document["title"],
                    document["source_type"],
                    document.get("source_uri", ""),
                    document["chunks_added"],
                    document["created_at"],
                ),
            )
            conn.commit()

    def can_access_document(self, doc_id: str, owner_user_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT owner_user_id FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return row is not None and row["owner_user_id"] == owner_user_id

    def delete_document_record(self, doc_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()


@lru_cache
def get_memory_store() -> MemoryStore:
    return MemoryStore()
