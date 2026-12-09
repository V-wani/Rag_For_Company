"""PostgreSQL database layer using psycopg3 aligned with infra/schema.sql."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.config import settings

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "infra" / "schema.sql"

DEFAULT_TENANT_ID = "default"
DEFAULT_OWNER_SUB = "local-user"
DEFAULT_ALLOWED_GROUPS = ["all"]


class DatabaseError(RuntimeError):
    """Raised when a PostgreSQL operation fails."""


def _normalize_uuid(value: str | None) -> str:
    if value:
        return str(uuid.UUID(str(value)))
    return str(uuid.uuid4())


def _normalize_doc_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    normalized = dict(row)
    normalized["id"] = str(normalized["id"])
    normalized["filename"] = normalized["title"]
    if "chunk_count" not in normalized or normalized["chunk_count"] is None:
        normalized["chunk_count"] = 0
    return normalized


@contextmanager
def connection() -> Iterator[psycopg.Connection[dict[str, Any]]]:
    """Open a Render PostgreSQL connection using DATABASE_URL from .env."""
    # Render provides a PostgreSQL connection URL. Prefer its external URL
    # for a FastAPI process running on your computer.
    url = settings.DATABASE_URL
    if not url:
        raise DatabaseError("DATABASE_URL is missing from .env")
    try:
        with psycopg.connect(url, row_factory=dict_row, connect_timeout=10) as conn:
            yield conn
    except psycopg.Error as exc:
        raise DatabaseError(f"PostgreSQL connection/query error: {exc}") from exc


get_connection = connection


def audit(
    conn: psycopg.Connection[Any],
    actor: str,
    tenant: str,
    action: str,
    detail: dict[str, Any],
) -> None:
    """Insert an audit log record using an open database connection."""
    conn.execute(
        "INSERT INTO audit_events (actor,tenant_id,action,detail) VALUES (%s,%s,%s,%s::jsonb)",
        (actor, tenant, action, json.dumps(detail)),
    )


def check_database() -> bool:
    """Verify PostgreSQL connectivity with a simple SELECT 1."""
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 AS ok")
            row = cur.fetchone()
            return bool(row and row.get("ok") == 1)


def init_schema() -> None:
    """Execute infra/schema.sql idempotently."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with connection() as conn:
        with conn.transaction():
            conn.execute(sql)


def create_document(
    *,
    filename: str,
    s3_key: str,
    status: str = "processing",
    document_id: str | None = None,
    tenant_id: str = DEFAULT_TENANT_ID,
    owner_sub: str = DEFAULT_OWNER_SUB,
    allowed_groups: list[str] | None = None,
    current_version: int = 1,
    content_type: str | None = None,
    file_size: int = 0,
    embedding_model: str | None = None,
) -> dict[str, Any]:
    """Insert or update a document metadata record and return it."""
    doc_id = _normalize_uuid(document_id)
    groups = allowed_groups if allowed_groups is not None else list(DEFAULT_ALLOWED_GROUPS)
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    id, tenant_id, title, owner_sub, allowed_groups,
                    s3_key, status, current_version
                )
                VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id,
                    title = EXCLUDED.title,
                    owner_sub = EXCLUDED.owner_sub,
                    allowed_groups = EXCLUDED.allowed_groups,
                    s3_key = EXCLUDED.s3_key,
                    status = EXCLUDED.status,
                    current_version = EXCLUDED.current_version
                RETURNING *
                """,
                (doc_id, tenant_id, filename, owner_sub, groups, s3_key, status, current_version),
            )
            row = cur.fetchone()
        conn.commit()
    result = _normalize_doc_row(row)
    assert result is not None
    return result


def update_document_status(
    document_id: str,
    *,
    status: str,
    current_version: int | None = None,
    chunk_count: int | None = None,
    embedding_model: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any] | None:
    """Update status (and optional version) for a document."""
    doc_id = _normalize_uuid(document_id)
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET status = %s,
                    current_version = COALESCE(%s, current_version)
                WHERE id = %s::uuid
                RETURNING *
                """,
                (status, current_version, doc_id),
            )
            row = cur.fetchone()
        conn.commit()
    normalized = _normalize_doc_row(row)
    if normalized is not None and chunk_count is not None:
        normalized["chunk_count"] = chunk_count
    return normalized


def get_document(document_id: str) -> dict[str, Any] | None:
    """Fetch a single document record by UUID."""
    try:
        doc_id = _normalize_uuid(document_id)
    except ValueError:
        return None
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM documents WHERE id = %s::uuid", (doc_id,))
            row = cur.fetchone()
    return _normalize_doc_row(row)


def list_documents(*, tenant_id: str = DEFAULT_TENANT_ID, limit: int = 100) -> list[dict[str, Any]]:
    """List ingested documents ordered by newest first, enriched with chunk counts from audit_events."""
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    d.*,
                    COALESCE((
                        SELECT (ae.detail->>'chunk_count')::int
                        FROM audit_events ae
                        WHERE ae.tenant_id = d.tenant_id
                          AND ae.action = 'document_ingested'
                          AND ae.detail->>'document_id' = d.id::text
                        ORDER BY ae.id DESC
                        LIMIT 1
                    ), 0) AS chunk_count
                FROM documents d
                WHERE d.tenant_id = %s
                ORDER BY d.created_at DESC
                LIMIT %s
                """,
                (tenant_id, limit),
            )
            rows = cur.fetchall()
    return [doc for r in rows if (doc := _normalize_doc_row(r)) is not None]


def delete_document(document_id: str) -> bool:
    """Delete a document record by UUID. Returns True if a row was deleted."""
    try:
        doc_id = _normalize_uuid(document_id)
    except ValueError:
        return False
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s::uuid", (doc_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted


def add_chat_message(
    *,
    session_id: str,
    role: str,
    content: str,
    tenant_id: str = DEFAULT_TENANT_ID,
    sources: list[dict[str, Any]] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Persist a user or assistant message in chat_messages."""
    conv_id = _normalize_uuid(session_id)
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_messages (tenant_id, conversation_id, role, content)
                VALUES (%s, %s::uuid, %s, %s)
                RETURNING *
                """,
                (tenant_id, conv_id, role, content),
            )
            row = cur.fetchone()
        conn.commit()
    assert row is not None
    res = dict(row)
    res["conversation_id"] = str(res["conversation_id"])
    return res


def get_session_messages(
    session_id: str,
    *,
    tenant_id: str = DEFAULT_TENANT_ID,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Fetch recent chat messages for a conversation in chronological order."""
    try:
        conv_id = _normalize_uuid(session_id)
    except ValueError:
        return []
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM (
                    SELECT * FROM chat_messages
                    WHERE tenant_id = %s AND conversation_id = %s::uuid
                    ORDER BY id DESC
                    LIMIT %s
                ) sub
                ORDER BY id ASC
                """,
                (tenant_id, conv_id, limit),
            )
            rows = cur.fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["conversation_id"] = str(item["conversation_id"])
        result.append(item)
    return result


def delete_session(session_id: str, *, tenant_id: str = DEFAULT_TENANT_ID) -> bool:
    """Delete all messages belonging to a conversation_id."""
    try:
        conv_id = _normalize_uuid(session_id)
    except ValueError:
        return False
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chat_messages WHERE tenant_id = %s AND conversation_id = %s::uuid",
                (tenant_id, conv_id),
            )
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted


def record_audit_event(
    *,
    action: str,
    detail: dict[str, Any],
    actor: str = DEFAULT_OWNER_SUB,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> None:
    """Insert an audit event into audit_events using connection() and audit()."""
    with connection() as conn:
        audit(conn, actor, tenant_id, action, detail)
        conn.commit()


def add_feedback(
    *,
    rating: int,
    note: str = "",
    actor: str = DEFAULT_OWNER_SUB,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> dict[str, Any]:
    """Insert user feedback (-1, 0, or 1) into the feedback table."""
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO feedback (tenant_id, actor, rating, note)
                VALUES (%s, %s, %s, %s)
                RETURNING *
                """,
                (tenant_id, actor, rating, note),
            )
            row = cur.fetchone()
        conn.commit()
    assert row is not None
    return dict(row)


def create_approval(
    *,
    question: str,
    requester: str = DEFAULT_OWNER_SUB,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> dict[str, Any]:
    """Create a pending approval request."""
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO approvals (tenant_id, requester, question)
                VALUES (%s, %s, %s)
                RETURNING *
                """,
                (tenant_id, requester, question),
            )
            row = cur.fetchone()
        conn.commit()
    assert row is not None
    res = dict(row)
    res["id"] = str(res["id"])
    return res
