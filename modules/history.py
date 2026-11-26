"""Conversation history manager coordinating SQLite storage and uploaded file cleanup."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from config import Settings
from database.db import DatabaseManager
from utils.helpers import generate_chat_title


class HistoryManager:
    """High-level API for creating, loading, clearing, and deleting chat sessions."""

    def __init__(self, db: DatabaseManager, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def create_chat(self, model: str | None = None) -> dict[str, Any]:
        """Create a brand new conversation and return its record."""
        conv_id = uuid.uuid4().hex[:12]
        return self.db.create_conversation(
            conversation_id=conv_id,
            title="New Chat",
            model=model or self.settings.nvidia_model,
        )

    def ensure_conversation(self, conversation_id: str | None, model: str | None = None) -> dict[str, Any]:
        """Return the requested conversation or create a new one if missing."""
        if conversation_id:
            existing = self.db.get_conversation(conversation_id)
            if existing:
                return existing

        conversations = self.db.list_conversations(limit=1)
        if conversations:
            return conversations[0]
        return self.create_chat(model=model)

    def list_chats(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent conversations for sidebar display."""
        return self.db.list_conversations(limit=limit)

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Fetch all messages in a conversation."""
        return self.db.get_messages(conversation_id)

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a message and auto-title the conversation on its first user prompt."""
        existing = self.db.get_conversation(conversation_id)
        if existing and existing.get("title") == "New Chat" and role == "user":
            self.db.update_conversation_title(conversation_id, generate_chat_title(content))
        return self.db.add_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata=metadata,
        )

    def clear_chat_context(self, conversation_id: str) -> None:
        """Clear all messages in the current conversation while keeping the session open."""
        self.db.clear_messages(conversation_id)

    def clear_documents(self, conversation_id: str) -> None:
        """Remove uploaded PDFs and FAISS vectors associated with a conversation."""
        self.db.clear_documents(conversation_id)
        upload_subdir = self.settings.upload_dir / conversation_id
        if upload_subdir.exists():
            shutil.rmtree(upload_subdir, ignore_errors=True)
        faiss_subdir = self.settings.faiss_dir / conversation_id
        if faiss_subdir.exists():
            shutil.rmtree(faiss_subdir, ignore_errors=True)

    def delete_chat(self, conversation_id: str) -> None:
        """Delete a conversation, its messages, uploaded PDFs, and FAISS index."""
        self.clear_documents(conversation_id)
        self.db.delete_conversation(conversation_id)
