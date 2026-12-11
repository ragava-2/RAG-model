"""Persistent SQLite conversation memory with strict per-user & per-conversation isolation."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from app.config import Settings
from app.schemas import (
    ChatMessageRecord,
    ConversationActionResponse,
    ConversationHistoryResponse,
    ConversationListResponse,
    ConversationSummary,
    NewConversationResponse,
    SourceCitation,
)

logger = logging.getLogger(__name__)

_CONV_ID_RE = re.compile(r"^[a-f0-9]{32}$")


class ConversationNotFoundError(Exception):
    """Raised when a requested conversation ID does not exist or is not owned by the caller."""


class InvalidConversationIdError(Exception):
    """Raised when a conversation ID is malformed or unsafe."""


def validate_conversation_id(conversation_id: str) -> str:
    """Validate 32-character hex UUID format to prevent ID guessing or injection."""
    if not isinstance(conversation_id, str) or not _CONV_ID_RE.match(conversation_id.strip()):
        raise InvalidConversationIdError("Invalid conversation ID format.")
    return conversation_id.strip()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _derive_title(question: str, max_len: int = 60) -> str:
    cleaned = " ".join(question.split())
    if len(cleaned) <= max_len:
        return cleaned or "New Conversation"
    return cleaned[: max_len - 3].rstrip() + "..."


class ChatMemoryStore:
    """SQLite-backed conversation store keeping each user and conversation isolated."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS conversations (
                            conversation_id TEXT PRIMARY KEY,
                            owner_id TEXT NOT NULL DEFAULT 'default',
                            title TEXT NOT NULL,
                            selected_document_ids_json TEXT NOT NULL DEFAULT '[]',
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    # Non-destructive migration for existing Phase 3/4 databases
                    existing_cols = {
                        row["name"]
                        for row in conn.execute("PRAGMA table_info(conversations)").fetchall()
                    }
                    if "owner_id" not in existing_cols:
                        conn.execute(
                            "ALTER TABLE conversations ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'default'"
                        )
                    if "selected_document_ids_json" not in existing_cols:
                        conn.execute(
                            "ALTER TABLE conversations ADD COLUMN selected_document_ids_json TEXT NOT NULL DEFAULT '[]'"
                        )

                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS messages (
                            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            conversation_id TEXT NOT NULL,
                            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                            content TEXT NOT NULL,
                            sources_json TEXT NOT NULL DEFAULT '[]',
                            status TEXT,
                            model TEXT,
                            created_at TEXT NOT NULL,
                            FOREIGN KEY(conversation_id)
                                REFERENCES conversations(conversation_id)
                                ON DELETE CASCADE
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                        ON messages(conversation_id, message_id)
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_conversations_owner_id
                        ON conversations(owner_id, updated_at)
                        """
                    )
            finally:
                conn.close()

    def create_conversation(
        self,
        title: str = "New Conversation",
        owner_id: str = "default",
    ) -> NewConversationResponse:
        """Create and persist a new conversation scoped to owner_id."""
        conv_id = uuid.uuid4().hex
        now = _utc_now_iso()
        clean_title = title.strip() if title and title.strip() else "New Conversation"
        clean_owner = owner_id or "default"

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO conversations (
                            conversation_id, owner_id, title, selected_document_ids_json, created_at, updated_at
                        )
                        VALUES (?, ?, ?, '[]', ?, ?)
                        """,
                        (conv_id, clean_owner, clean_title, now, now),
                    )
            finally:
                conn.close()

        return NewConversationResponse(
            conversation_id=conv_id,
            title=clean_title,
            created_at=datetime.fromisoformat(now),
        )

    def conversation_exists(self, conversation_id: str, owner_id: Optional[str] = None) -> bool:
        """Check whether a validated conversation exists (and matches owner_id if provided)."""
        conv_id = validate_conversation_id(conversation_id)
        conn = self._connect()
        try:
            if owner_id is not None:
                row = conn.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ? AND owner_id = ?",
                    (conv_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ?",
                    (conv_id,),
                ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get_selected_document_ids(
        self,
        conversation_id: str,
        owner_id: Optional[str] = None,
    ) -> list[str]:
        """Return persisted document filter IDs for this conversation."""
        conv_id = validate_conversation_id(conversation_id)
        conn = self._connect()
        try:
            if owner_id is not None:
                row = conn.execute(
                    "SELECT selected_document_ids_json FROM conversations WHERE conversation_id = ? AND owner_id = ?",
                    (conv_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT selected_document_ids_json FROM conversations WHERE conversation_id = ?",
                    (conv_id,),
                ).fetchone()
            if row is None:
                raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")
            return list(json.loads(row["selected_document_ids_json"] or "[]"))
        finally:
            conn.close()

    def set_selected_document_ids(
        self,
        conversation_id: str,
        document_ids: Sequence[str],
        owner_id: Optional[str] = None,
    ) -> None:
        """Persist document filter IDs for a conversation."""
        conv_id = validate_conversation_id(conversation_id)
        payload = json.dumps(list(document_ids))
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    if owner_id is not None:
                        cursor = conn.execute(
                            "UPDATE conversations SET selected_document_ids_json = ? WHERE conversation_id = ? AND owner_id = ?",
                            (payload, conv_id, owner_id),
                        )
                    else:
                        cursor = conn.execute(
                            "UPDATE conversations SET selected_document_ids_json = ? WHERE conversation_id = ?",
                            (payload, conv_id),
                        )
                    if cursor.rowcount == 0:
                        raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")
            finally:
                conn.close()

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: Optional[list[SourceCitation]] = None,
        status: Optional[str] = None,
        model: Optional[str] = None,
        owner_id: Optional[str] = None,
    ) -> ChatMessageRecord:
        """Append a user or assistant message to an existing owned conversation."""
        conv_id = validate_conversation_id(conversation_id)
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported message role: {role}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must not be empty.")

        now = _utc_now_iso()
        sources_payload = json.dumps([s.model_dump() for s in (sources or [])])

        with self._lock:
            conn = self._connect()
            try:
                if owner_id is not None:
                    conv_row = conn.execute(
                        "SELECT title FROM conversations WHERE conversation_id = ? AND owner_id = ?",
                        (conv_id, owner_id),
                    ).fetchone()
                else:
                    conv_row = conn.execute(
                        "SELECT title FROM conversations WHERE conversation_id = ?",
                        (conv_id,),
                    ).fetchone()

                if conv_row is None:
                    raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")

                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO messages (
                            conversation_id, role, content, sources_json, status, model, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (conv_id, role, content.strip(), sources_payload, status, model, now),
                    )
                    message_id = int(cursor.lastrowid)

                    new_title = conv_row["title"]
                    if role == "user" and new_title == "New Conversation":
                        new_title = _derive_title(content)

                    conn.execute(
                        """
                        UPDATE conversations
                        SET title = ?, updated_at = ?
                        WHERE conversation_id = ?
                        """,
                        (new_title, now, conv_id),
                    )
            finally:
                conn.close()

        return ChatMessageRecord(
            message_id=message_id,
            conversation_id=conv_id,
            role=role,  # type: ignore[arg-type]
            content=content.strip(),
            sources=list(sources or []),
            status=status,
            model=model,
            created_at=datetime.fromisoformat(now),
        )

    def get_conversation_history(
        self,
        conversation_id: str,
        owner_id: Optional[str] = None,
    ) -> ConversationHistoryResponse:
        """Return full chronological message history for one owned conversation."""
        conv_id = validate_conversation_id(conversation_id)
        conn = self._connect()
        try:
            if owner_id is not None:
                conv_row = conn.execute(
                    """
                    SELECT conversation_id, title, selected_document_ids_json, created_at, updated_at
                    FROM conversations
                    WHERE conversation_id = ? AND owner_id = ?
                    """,
                    (conv_id, owner_id),
                ).fetchone()
            else:
                conv_row = conn.execute(
                    """
                    SELECT conversation_id, title, selected_document_ids_json, created_at, updated_at
                    FROM conversations
                    WHERE conversation_id = ?
                    """,
                    (conv_id,),
                ).fetchone()

            if conv_row is None:
                raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")

            rows = conn.execute(
                """
                SELECT message_id, conversation_id, role, content, sources_json, status, model, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY message_id ASC
                """,
                (conv_id,),
            ).fetchall()
        finally:
            conn.close()

        messages: list[ChatMessageRecord] = []
        for row in rows:
            raw_sources = json.loads(row["sources_json"] or "[]")
            parsed_sources = [SourceCitation.model_validate(s) for s in raw_sources]
            messages.append(
                ChatMessageRecord(
                    message_id=int(row["message_id"]),
                    conversation_id=row["conversation_id"],
                    role=row["role"],
                    content=row["content"],
                    sources=parsed_sources,
                    status=row["status"],
                    model=row["model"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                )
            )

        selected_docs = list(json.loads(conv_row["selected_document_ids_json"] or "[]"))
        return ConversationHistoryResponse(
            conversation_id=conv_row["conversation_id"],
            title=conv_row["title"],
            created_at=datetime.fromisoformat(conv_row["created_at"]),
            updated_at=datetime.fromisoformat(conv_row["updated_at"]),
            selected_document_ids=selected_docs,
            total_messages=len(messages),
            messages=messages,
        )

    def get_recent_messages(
        self,
        conversation_id: str,
        limit: int = 6,
        owner_id: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Return up to `limit` most recent messages formatted for LLM conversation memory."""
        conv_id = validate_conversation_id(conversation_id)
        if limit <= 0:
            return []

        conn = self._connect()
        try:
            if owner_id is not None:
                conv_row = conn.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ? AND owner_id = ?",
                    (conv_id, owner_id),
                ).fetchone()
            else:
                conv_row = conn.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ?",
                    (conv_id,),
                ).fetchone()

            if conv_row is None:
                raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")

            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE conversation_id = ?
                ORDER BY message_id DESC
                LIMIT ?
                """,
                (conv_id, limit),
            ).fetchall()
        finally:
            conn.close()

        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def list_conversations(self, owner_id: Optional[str] = None) -> ConversationListResponse:
        """List persisted conversations for an owner (or all if None) sorted newest first."""
        conn = self._connect()
        try:
            base_query = """
                SELECT
                    c.conversation_id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.message_id) AS message_count,
                    (
                        SELECT m2.content
                        FROM messages m2
                        WHERE m2.conversation_id = c.conversation_id
                        ORDER BY m2.message_id DESC
                        LIMIT 1
                    ) AS last_message_content
                FROM conversations c
                LEFT JOIN messages m ON c.conversation_id = m.conversation_id
            """
            if owner_id is not None:
                rows = conn.execute(
                    base_query + " WHERE c.owner_id = ? GROUP BY c.conversation_id ORDER BY c.updated_at DESC",
                    (owner_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    base_query + " GROUP BY c.conversation_id ORDER BY c.updated_at DESC"
                ).fetchall()
        finally:
            conn.close()

        summaries = []
        for row in rows:
            raw_preview = row["last_message_content"]
            preview = _derive_title(raw_preview, max_len=110) if raw_preview else None
            summaries.append(
                ConversationSummary(
                    conversation_id=row["conversation_id"],
                    title=row["title"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    message_count=int(row["message_count"]),
                    last_message_preview=preview,
                )
            )
        return ConversationListResponse(
            total_conversations=len(summaries),
            conversations=summaries,
        )

    def rename_conversation(
        self,
        conversation_id: str,
        title: str,
        owner_id: Optional[str] = None,
    ) -> ConversationSummary:
        """Update the title of an existing owned conversation."""
        conv_id = validate_conversation_id(conversation_id)
        cleaned_title = " ".join((title or "").split()).strip()
        if not cleaned_title:
            raise ValueError("Conversation title must not be empty.")
        cleaned_title = cleaned_title[:120]
        now = _utc_now_iso()

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    if owner_id is not None:
                        cursor = conn.execute(
                            "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ? AND owner_id = ?",
                            (cleaned_title, now, conv_id, owner_id),
                        )
                    else:
                        cursor = conn.execute(
                            "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                            (cleaned_title, now, conv_id),
                        )
                    if cursor.rowcount == 0:
                        raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")

                row = conn.execute(
                    """
                    SELECT
                        c.conversation_id,
                        c.title,
                        c.created_at,
                        c.updated_at,
                        COUNT(m.message_id) AS message_count,
                        (
                            SELECT m2.content
                            FROM messages m2
                            WHERE m2.conversation_id = c.conversation_id
                            ORDER BY m2.message_id DESC
                            LIMIT 1
                        ) AS last_message_content
                    FROM conversations c
                    LEFT JOIN messages m ON c.conversation_id = m.conversation_id
                    WHERE c.conversation_id = ?
                    GROUP BY c.conversation_id
                    """,
                    (conv_id,),
                ).fetchone()
            finally:
                conn.close()

        raw_preview = row["last_message_content"]
        return ConversationSummary(
            conversation_id=row["conversation_id"],
            title=row["title"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            message_count=int(row["message_count"]),
            last_message_preview=_derive_title(raw_preview, max_len=110) if raw_preview else None,
        )

    def clear_conversation(
        self,
        conversation_id: str,
        owner_id: Optional[str] = None,
    ) -> ConversationActionResponse:
        """Delete all messages in an owned conversation while keeping the conversation entry."""
        conv_id = validate_conversation_id(conversation_id)
        now = _utc_now_iso()

        with self._lock:
            conn = self._connect()
            try:
                if owner_id is not None:
                    conv_row = conn.execute(
                        "SELECT 1 FROM conversations WHERE conversation_id = ? AND owner_id = ?",
                        (conv_id, owner_id),
                    ).fetchone()
                else:
                    conv_row = conn.execute(
                        "SELECT 1 FROM conversations WHERE conversation_id = ?",
                        (conv_id,),
                    ).fetchone()
                if conv_row is None:
                    raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")

                with conn:
                    conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
                    conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                        ("New Conversation", now, conv_id),
                    )
            finally:
                conn.close()

        return ConversationActionResponse(
            message="Conversation history cleared.",
            conversation_id=conv_id,
        )

    def delete_conversation(
        self,
        conversation_id: str,
        owner_id: Optional[str] = None,
    ) -> ConversationActionResponse:
        """Delete an owned conversation and all of its messages."""
        conv_id = validate_conversation_id(conversation_id)

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    if owner_id is not None:
                        cursor = conn.execute(
                            "DELETE FROM conversations WHERE conversation_id = ? AND owner_id = ?",
                            (conv_id, owner_id),
                        )
                    else:
                        cursor = conn.execute(
                            "DELETE FROM conversations WHERE conversation_id = ?",
                            (conv_id,),
                        )
                    if cursor.rowcount == 0:
                        raise ConversationNotFoundError(f"Conversation '{conv_id}' was not found.")
            finally:
                conn.close()

        return ConversationActionResponse(
            message="Conversation deleted successfully.",
            conversation_id=conv_id,
        )


_MEMORY_LOCK = threading.Lock()
_MEMORY_CACHE: dict[Path, ChatMemoryStore] = {}


def get_chat_memory_store(settings: Settings) -> ChatMemoryStore:
    """Return a cached ChatMemoryStore instance for the configured SQLite path."""
    resolved = settings.chat_db_path.resolve()
    store = _MEMORY_CACHE.get(resolved)
    if store is not None:
        return store

    with _MEMORY_LOCK:
        store = _MEMORY_CACHE.get(resolved)
        if store is None:
            store = ChatMemoryStore(db_path=resolved)
            _MEMORY_CACHE[resolved] = store
        return store
