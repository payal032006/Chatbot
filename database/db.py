"""SQLite persistence layer for conversations, messages, and uploaded PDF metadata."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from utils.helpers import utc_now_iso


class DatabaseManager:
    """Manages SQLite schema and CRUD operations for chat history and document records."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required SQLite tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata_json TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_id
                    ON messages(conversation_id, id);

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    num_pages INTEGER NOT NULL,
                    num_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_documents_conv_id
                    ON documents(conversation_id);
                """
            )

    def create_conversation(
        self, conversation_id: str, title: str = "New Chat", model: str | None = None
    ) -> dict[str, Any]:
        """Insert a new conversation row and return it."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, title, model, now, now),
            )
        return {
            "id": conversation_id,
            "title": title,
            "model": model,
            "created_at": now,
            "updated_at": now,
        }

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch a single conversation by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, model, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        """List conversations ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.model,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_conversation_title(self, conversation_id: str, title: str) -> None:
        """Rename a conversation and refresh its updated timestamp."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, conversation_id),
            )

    def update_conversation_model(self, conversation_id: str, model: str) -> None:
        """Update the model associated with a conversation."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE conversations SET model = ? WHERE id = ?",
                (model, conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and cascade-delete its messages and document records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Append a message to a conversation and bump conversation updated_at."""
        ts = timestamp or utc_now_iso()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, timestamp, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, ts, metadata_json),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (ts, conversation_id),
            )
            msg_id = cursor.lastrowid
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "timestamp": ts,
            "metadata": metadata or {},
        }

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Return all messages in chronological order for a conversation."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, timestamp, metadata_json
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            try:
                metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            except json.JSONDecodeError:
                metadata = {}
            results.append(
                {
                    "id": row["id"],
                    "conversation_id": row["conversation_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "timestamp": row["timestamp"],
                    "metadata": metadata,
                }
            )
        return results

    def clear_messages(self, conversation_id: str) -> None:
        """Delete all messages in a conversation without deleting the conversation itself."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute(
                "UPDATE conversations SET title = 'New Chat', updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

    def add_document(
        self,
        conversation_id: str,
        filename: str,
        file_path: str,
        num_pages: int,
        num_chunks: int,
    ) -> dict[str, Any]:
        """Record an uploaded PDF document linked to a conversation."""
        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (conversation_id, filename, file_path, num_pages, num_chunks, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, filename, file_path, num_pages, num_chunks, now),
            )
            doc_id = cursor.lastrowid
        return {
            "id": doc_id,
            "conversation_id": conversation_id,
            "filename": filename,
            "file_path": file_path,
            "num_pages": num_pages,
            "num_chunks": num_chunks,
            "created_at": now,
        }

    def get_documents(self, conversation_id: str) -> list[dict[str, Any]]:
        """List uploaded PDF documents associated with a conversation."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, filename, file_path, num_pages, num_chunks, created_at
                FROM documents
                WHERE conversation_id = ?
                ORDER BY id DESC
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_documents(self, conversation_id: str) -> list[str]:
        """Remove document records for a conversation and return their stored file paths."""
        docs = self.get_documents(conversation_id)
        paths = [d["file_path"] for d in docs if d.get("file_path")]
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE conversation_id = ?", (conversation_id,))
        return paths
