"""Conversation memory backed by PostgreSQL chat_messages (ATLAS-Enterprise-AI style)."""

from __future__ import annotations

import uuid
from typing import Any

from app.db import add_chat_message, connection, get_session_messages

DEFAULT_TENANT_ID = "default"
MEMORY_TURNS = 6


def get_or_create_session(session_id: str | None = None, *, title: str = "Company RAG Chat") -> str:
    """Return a valid UUID conversation ID."""
    if session_id:
        try:
            return str(uuid.UUID(str(session_id)))
        except ValueError:
            pass
    return str(uuid.uuid4())


def history(tenant: str, conversation_id: uuid.UUID | str) -> list[dict[str, str]]:
    """Load recent user/assistant turns for a tenant and conversation_id."""
    conv_id = str(uuid.UUID(str(conversation_id)))
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM (
                SELECT id, role, content FROM chat_messages
                WHERE tenant_id = %s AND conversation_id = %s::uuid
                ORDER BY id DESC LIMIT %s
            ) recent
            ORDER BY id ASC
            """,
            (tenant, conv_id, MEMORY_TURNS * 2),
        ).fetchall()
    return [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]


def load_history(session_id: str, *, limit: int = 10) -> list[dict[str, str]]:
    """Load recent user/assistant turns formatted for Ollama chat history."""
    rows = get_session_messages(session_id, limit=limit)
    return [
        {"role": str(r["role"]), "content": str(r["content"])}
        for r in rows
        if r.get("role") in {"user", "assistant"} and r.get("content")
    ]


def save_turn(
    *,
    session_id: str,
    question: str,
    answer: str,
    tenant_id: str = DEFAULT_TENANT_ID,
    sources: list[dict[str, Any]] | None = None,
    model: str | None = None,
) -> None:
    """Persist a user question and assistant response in PostgreSQL."""
    add_chat_message(session_id=session_id, role="user", content=question, tenant_id=tenant_id)
    add_chat_message(
        session_id=session_id,
        role="assistant",
        content=answer,
        tenant_id=tenant_id,
        sources=sources or [],
        model=model,
    )
