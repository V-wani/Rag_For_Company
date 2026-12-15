"""FastAPI entrypoint for RAGFlow AI with API auth, rate limiting, security headers, and HITL."""

from __future__ import annotations

import hmac
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.aws import S3StorageError, get_s3_service
from app.config import settings
from app.db import (
    DatabaseError,
    add_feedback,
    audit,
    check_database,
    connection,
    create_approval,
    delete_document as db_delete_document,
    get_document as db_get_document,
    get_session_messages,
    init_schema,
    list_documents as db_list_documents,
    record_audit_event,
)
from app.demo_context import Principal, principal
from app.guardrails import GuardrailViolationError, classify_input
from app.observability import (
    get_observability_status,
    init_observability,
    shutdown_observability,
)
from app.rag import RAGPipeline
from app.services.ollama_service import (
    OllamaError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    OllamaUnavailableError,
    get_ollama_service,
)
from app.vector import PineconeDimensionMismatchError, PineconeVectorError, get_vector_store
from worker.ingest import DocumentExtractionError, ingest_document, validate_upload_bytes

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

HITL_ACTION_TERMS = ("delete", "export", "send to", "update policy")
RATE_LIMITED_PATHS = {"/api/chat", "/api/chat/stream", "/api/documents/upload"}
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = Lock()


def _extract_token(authorization: str | None, x_api_key: str | None) -> str:
    if x_api_key:
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _require_api_auth(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> Principal:
    """Authenticate API callers when APP_API_KEY is configured (mandatory in production)."""
    expected = settings.APP_API_KEY
    if settings.is_production and not expected:
        raise HTTPException(
            status_code=503,
            detail="Server misconfigured: APP_API_KEY is required in production.",
        )
    if expected:
        provided = _extract_token(authorization, x_api_key)
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Unauthorized: invalid API key.")
    return principal()


def _require_admin_auth(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> Principal:
    """Authenticate admin endpoints using ADMIN_API_KEY (or APP_API_KEY in non-prod if unset)."""
    expected = settings.ADMIN_API_KEY or ("" if settings.is_production else settings.APP_API_KEY)
    if settings.is_production and not expected:
        raise HTTPException(
            status_code=503,
            detail="Server misconfigured: ADMIN_API_KEY is required in production.",
        )
    if expected:
        provided = _extract_token(authorization, x_api_key)
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Forbidden: invalid admin key.")
    p = principal()
    if not p.admin:
        raise HTTPException(status_code=403, detail="Admin access required.")
    return p


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize Rius observability and ensure PostgreSQL schema exists on startup."""
    init_observability()
    try:
        init_schema()
    except Exception as exc:
        logger.warning("Startup PostgreSQL schema initialization skipped/failed: %s", exc)
    yield
    shutdown_observability()


app = FastAPI(
    title="RAGFlow AI",
    description="Company RAG API powered by local Ollama, AWS S3, Pinecone, PostgreSQL, and Rius.",
    version="2.0.0",
    docs_url="/api/docs" if settings.EXPOSE_API_DOCS else None,
    redoc_url="/api/redoc" if settings.EXPOSE_API_DOCS else None,
    openapi_url="/api/openapi.json" if settings.EXPOSE_API_DOCS else None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    """Apply sliding-window rate limits to expensive endpoints and attach security headers."""
    if request.url.path in RATE_LIMITED_PATHS and request.method == "POST":
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        cutoff = now - 60.0
        with _rate_lock:
            bucket = _rate_buckets[client_ip]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= settings.RATE_LIMIT_PER_MINUTE:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please try again shortly."},
                    headers={"Retry-After": "60"},
                )
            bucket.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'"
    )
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    num_predict: int | None = Field(default=None, ge=1, le=4096)


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=-1, le=1)
    note: str = Field(default="", max_length=500)


class ApprovalDecision(BaseModel):
    approve: bool


def _raise_http_for_error(exc: Exception) -> None:
    """Log detailed diagnostics server-side and return safe error responses to clients."""
    logger.exception("API request failed: %s", type(exc).__name__)
    if isinstance(exc, (GuardrailViolationError, DocumentExtractionError, ValueError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, OllamaModelNotFoundError):
        raise HTTPException(
            status_code=424,
            detail="Configured local AI model is not available on the Ollama server.",
        ) from exc
    if isinstance(exc, OllamaTimeoutError):
        raise HTTPException(status_code=504, detail="AI inference timed out.") from exc
    if isinstance(exc, (OllamaUnavailableError, OllamaError)):
        raise HTTPException(
            status_code=503,
            detail="Local AI inference service is unavailable.",
        ) from exc
    if isinstance(exc, PineconeDimensionMismatchError):
        raise HTTPException(
            status_code=409,
            detail="Vector index dimension configuration mismatch.",
        ) from exc
    if isinstance(exc, PineconeVectorError):
        raise HTTPException(status_code=502, detail="Vector search service error.") from exc
    if isinstance(exc, S3StorageError):
        raise HTTPException(status_code=502, detail="Document storage service error.") from exc
    if isinstance(exc, DatabaseError):
        raise HTTPException(status_code=502, detail="Database service error.") from exc
    raise HTTPException(status_code=500, detail="Internal server error.") from exc


def _validate_uuid_or_400(raw_id: str, label: str) -> str:
    try:
        return str(uuid.UUID(str(raw_id)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {label} format.") from exc


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Serve the RAG chat and document management UI."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "embed_model": settings.OLLAMA_EMBED_MODEL,
            "chat_model": settings.OLLAMA_CHAT_MODEL,
            "index_name": settings.PINECONE_INDEX_NAME,
        },
    )


@app.get("/health/live")
async def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
async def health_ready() -> dict[str, str]:
    try:
        if not check_database():
            raise HTTPException(status_code=503, detail="Database unavailable")
        return {"status": "ready"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc


@app.get("/health")
async def health() -> dict[str, Any]:
    """Check health of Ollama, Pinecone, PostgreSQL, and S3 without leaking secrets or internal errors."""
    ollama = get_ollama_service()
    checks: dict[str, dict[str, Any]] = {}

    try:
        ollama.ensure_model_available(ollama.embed_model)
        ollama.ensure_model_available(ollama.chat_model)
        checks["ollama"] = {"ok": True}
    except Exception as exc:
        logger.warning("Health check failed for ollama: %s", exc)
        checks["ollama"] = {"ok": False}

    try:
        dim = get_vector_store().verify_index_dimension(create_if_missing=False)
        checks["pinecone"] = {"ok": True, "dimension": dim}
    except Exception as exc:
        logger.warning("Health check failed for pinecone: %s", exc)
        checks["pinecone"] = {"ok": False}

    try:
        checks["postgresql"] = {"ok": check_database()}
    except Exception as exc:
        logger.warning("Health check failed for postgresql: %s", exc)
        checks["postgresql"] = {"ok": False}

    try:
        checks["s3"] = {"ok": get_s3_service().check_bucket()}
    except Exception as exc:
        logger.warning("Health check failed for s3: %s", exc)
        checks["s3"] = {"ok": False}

    overall = all(checks[k]["ok"] for k in ("ollama", "pinecone", "postgresql", "s3"))
    payload: dict[str, Any] = {
        "status": "healthy" if overall else "degraded",
        "ai_provider": "ollama",
        "embed_model": ollama.embed_model,
        "chat_model": ollama.chat_model,
        "embed_dim": ollama.embed_dim,
        **checks,
    }
    if not settings.is_production:
        payload["observability"] = get_observability_status()
    return payload


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    p: Principal = Depends(_require_api_auth),
) -> dict[str, Any]:
    """Upload a document to S3, extract/chunk text (with OCR fallback), embed via Ollama, and store in Pinecone."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    max_bytes = settings.MAX_UPLOAD_BYTES
    chunks: list[bytes] = []
    total_read = 0
    while True:
        piece = await file.read(1024 * 1024)
        if not piece:
            break
        total_read += len(piece)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(piece)

    content = b"".join(chunks)
    try:
        validate_upload_bytes(file.filename, content)
        result = await run_in_threadpool(
            ingest_document,
            filename=file.filename,
            content=content,
            content_type=file.content_type,
            tenant_id=p.tenant,
            owner_sub=p.subject,
            allowed_groups=list(p.groups),
        )
        return {
            "document_id": result.document_id,
            "filename": result.filename,
            "chunk_count": result.chunk_count,
            "embedding_model": result.embedding_model,
            "embedding_dim": result.embedding_dim,
            "status": result.status,
        }
    except Exception as exc:
        _raise_http_for_error(exc)


@app.get("/api/documents")
async def get_documents(p: Principal = Depends(_require_api_auth)) -> dict[str, Any]:
    """List ingested documents from PostgreSQL."""
    try:
        docs = db_list_documents(tenant_id=p.tenant)
        safe_docs = [
            {
                "id": d["id"],
                "title": d["title"],
                "filename": d["filename"],
                "status": d["status"],
                "current_version": d["current_version"],
                "chunk_count": d.get("chunk_count", 0),
                "created_at": d["created_at"],
            }
            for d in docs
        ]
        return {"documents": safe_docs}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.delete("/api/documents/{document_id}")
async def remove_document(
    document_id: str,
    p: Principal = Depends(_require_api_auth),
) -> dict[str, Any]:
    """Delete a document belonging to the caller's tenant from Pinecone, S3, and PostgreSQL."""
    doc_uuid = _validate_uuid_or_400(document_id, "document_id")
    try:
        doc = db_get_document(doc_uuid)
        if not doc or doc.get("tenant_id") != p.tenant:
            raise HTTPException(status_code=404, detail="Document not found.")

        get_vector_store().delete_by_document_id(doc_uuid)
        get_s3_service().delete_object(doc["s3_key"])
        db_delete_document(doc_uuid)
        record_audit_event(
            actor=p.subject,
            tenant_id=p.tenant,
            action="document_deleted",
            detail={"document_id": doc_uuid, "title": doc["title"]},
        )
        return {"deleted": True, "document_id": doc_uuid}
    except HTTPException:
        raise
    except Exception as exc:
        _raise_http_for_error(exc)


def _enforce_guardrails_and_hitl(
    question: str,
    p: Principal,
    session_id: str | None = None,
) -> dict[str, Any] | None:
    """Validate input against guardrails and queue HITL approval for sensitive actions."""
    if session_id is not None:
        session_id = _validate_uuid_or_400(session_id, "session_id")

    reason = classify_input(question)
    if reason:
        record_audit_event(
            actor=p.subject,
            tenant_id=p.tenant,
            action="guardrail_input_blocked",
            detail={"reason": reason},
        )
        raise HTTPException(
            status_code=400,
            detail=f"Input guardrail blocked this request ({reason}).",
        )

    if settings.HITL_ENABLED and any(term in question.lower() for term in HITL_ACTION_TERMS):
        approval = create_approval(
            question=question,
            requester=p.subject,
            tenant_id=p.tenant,
        )
        approval_id = str(approval["id"])
        record_audit_event(
            actor=p.subject,
            tenant_id=p.tenant,
            action="approval_requested",
            detail={"id": approval_id},
        )
        return {
            "session_id": session_id or str(uuid.uuid4()),
            "question": question,
            "answer": (
                "This request requires administrator approval before any action "
                f"(Approval ID: {approval_id}). Click 'Review Approval' below or open Approvals to approve or reject it."
            ),
            "model": settings.OLLAMA_CHAT_MODEL,
            "sources": [],
            "status": "pending_approval",
            "approval_id": approval_id,
        }

    return None


@app.post("/api/chat")
async def chat(payload: ChatRequest, p: Principal = Depends(_require_api_auth)) -> dict[str, Any]:
    """Execute the RAG pipeline and return a complete grounded answer."""
    hitl_response = _enforce_guardrails_and_hitl(payload.question, p, payload.session_id)
    if hitl_response is not None:
        return hitl_response

    try:
        pipeline = RAGPipeline()
        result = await run_in_threadpool(
            pipeline.answer_question,
            payload.question,
            session_id=payload.session_id,
            top_k=payload.top_k,
            temperature=payload.temperature,
            num_predict=payload.num_predict,
        )
        return {
            "session_id": result.session_id,
            "question": result.question,
            "answer": result.answer,
            "model": result.model,
            "sources": result.sources,
            "status": result.status,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }
    except Exception as exc:
        _raise_http_for_error(exc)


@app.post("/api/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    p: Principal = Depends(_require_api_auth),
) -> StreamingResponse:
    """Stream grounded RAG chat tokens as Server-Sent Events (SSE)."""
    hitl_response = _enforce_guardrails_and_hitl(payload.question, p, payload.session_id)
    if hitl_response is not None:
        def hitl_generator():
            yield f"data: {json.dumps({'type': 'sources', 'session_id': hitl_response['session_id'], 'sources': []})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'content': hitl_response['answer']})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'session_id': hitl_response['session_id'], 'model': hitl_response['model'], 'sources': [], 'status': 'pending_approval', 'approval_id': hitl_response['approval_id']})}\n\n"

        return StreamingResponse(
            hitl_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "Connection": "keep-alive"},
        )

    pipeline = RAGPipeline()

    def event_generator():
        try:
            for event in pipeline.stream_answer(
                payload.question,
                session_id=payload.session_id,
                top_k=payload.top_k,
                temperature=payload.temperature,
                num_predict=payload.num_predict,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except OllamaModelNotFoundError:
            yield f"data: {json.dumps({'type': 'error', 'status': 424, 'detail': 'Configured local AI model is not available on Ollama.'})}\n\n"
        except OllamaTimeoutError:
            yield f"data: {json.dumps({'type': 'error', 'status': 504, 'detail': 'Local AI inference timed out.'})}\n\n"
        except (OllamaUnavailableError, OllamaError):
            yield f"data: {json.dumps({'type': 'error', 'status': 503, 'detail': 'Local AI inference service (Ollama) is unavailable.'})}\n\n"
        except PineconeVectorError:
            yield f"data: {json.dumps({'type': 'error', 'status': 502, 'detail': 'Vector search service error.'})}\n\n"
        except DatabaseError:
            yield f"data: {json.dumps({'type': 'error', 'status': 502, 'detail': 'Database service error.'})}\n\n"
        except Exception as exc:
            logger.exception("Streaming chat error: %s", type(exc).__name__)
            yield f"data: {json.dumps({'type': 'error', 'status': 500, 'detail': 'Unable to complete chat response.'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "Connection": "keep-alive"},
    )


@app.get("/api/sessions/{session_id}/messages")
async def session_messages(
    session_id: str,
    p: Principal = Depends(_require_api_auth),
) -> dict[str, Any]:
    """Return conversation history for a chat session."""
    conv_uuid = _validate_uuid_or_400(session_id, "session_id")
    try:
        messages = get_session_messages(conv_uuid, tenant_id=p.tenant)
        return {"session_id": conv_uuid, "messages": messages}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.post("/api/feedback")
async def submit_feedback(
    body: FeedbackRequest,
    p: Principal = Depends(_require_api_auth),
) -> dict[str, Any]:
    """Save user feedback into PostgreSQL feedback table."""
    try:
        add_feedback(rating=body.rating, note=body.note, actor=p.subject, tenant_id=p.tenant)
        return {"saved": True}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.get("/api/admin/metrics")
async def admin_metrics(p: Principal = Depends(_require_admin_auth)) -> dict[str, Any]:
    try:
        with connection() as conn:
            docs = conn.execute(
                "SELECT status, count(*) AS total FROM documents WHERE tenant_id=%s GROUP BY status",
                (p.tenant,),
            ).fetchall()
            fb = conn.execute(
                "SELECT rating, count(*) AS total FROM feedback WHERE tenant_id=%s GROUP BY rating",
                (p.tenant,),
            ).fetchall()
        return {"documents": docs, "feedback": fb}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.get("/api/admin/guardrails")
async def guardrail_metrics(p: Principal = Depends(_require_admin_auth)) -> dict[str, Any]:
    try:
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT action, count(*) AS total FROM audit_events
                WHERE tenant_id=%s AND action IN ('guardrail_input_blocked','guardrail_output_blocked')
                GROUP BY action ORDER BY action
                """,
                (p.tenant,),
            ).fetchall()
        return {"events": rows, "mode": "deterministic_local"}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.get("/api/approvals")
async def list_approvals(p: Principal = Depends(_require_admin_auth)) -> dict[str, Any]:
    try:
        with connection() as conn:
            rows = conn.execute(
                "SELECT id, requester, question, status, reviewer, created_at, reviewed_at "
                "FROM approvals WHERE tenant_id=%s ORDER BY created_at DESC LIMIT 100",
                (p.tenant,),
            ).fetchall()
        for row in rows:
            row["id"] = str(row["id"])
        return {"approvals": rows}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.post("/api/approvals/{approval_id}/decision")
async def decide_approval(
    approval_id: uuid.UUID,
    body: ApprovalDecision,
    p: Principal = Depends(_require_admin_auth),
) -> dict[str, Any]:
    try:
        new_status = "approved" if body.approve else "rejected"
        with connection() as conn:
            row = conn.execute(
                "UPDATE approvals SET status=%s, reviewer=%s, reviewed_at=now() "
                "WHERE id=%s::uuid AND tenant_id=%s AND status='pending' RETURNING id",
                (new_status, p.subject, str(approval_id), p.tenant),
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Pending approval not found")
            audit(
                conn,
                p.subject,
                p.tenant,
                "approval_decided",
                {"id": str(approval_id), "approved": body.approve},
            )
            conn.commit()
        return {"status": new_status, "executed": False}
    except HTTPException:
        raise
    except Exception as exc:
        _raise_http_for_error(exc)
