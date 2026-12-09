"""FastAPI entrypoint modeled on ATLAS-Enterprise-AI with local Ollama + S3 + Pinecone + PostgreSQL + Rius."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse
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
from worker.ingest import DocumentExtractionError, ingest_document

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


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
    title="RAG_For_Company",
    description="Company RAG API powered by local Ollama, AWS S3, Pinecone, PostgreSQL, and Rius.",
    version="2.0.0",
    docs_url="/api/docs",
    lifespan=lifespan,
)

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
    if isinstance(exc, (GuardrailViolationError, DocumentExtractionError, ValueError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, OllamaModelNotFoundError):
        raise HTTPException(status_code=424, detail=str(exc)) from exc
    if isinstance(exc, OllamaTimeoutError):
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    if isinstance(exc, (OllamaUnavailableError, OllamaError)):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if isinstance(exc, PineconeDimensionMismatchError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, (PineconeVectorError, S3StorageError, DatabaseError)):
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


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
    """Check health of Ollama, Pinecone, PostgreSQL, S3, and Rius."""
    ollama = get_ollama_service()
    status: dict[str, Any] = {
        "ai_provider": "ollama",
        "embed_model": ollama.embed_model,
        "chat_model": ollama.chat_model,
        "embed_dim": ollama.embed_dim,
        "observability": get_observability_status(),
    }

    try:
        models = ollama.list_models()
        ollama.ensure_model_available(ollama.embed_model)
        ollama.ensure_model_available(ollama.chat_model)
        status["ollama"] = {"ok": True, "models": models}
    except Exception as exc:
        status["ollama"] = {"ok": False, "error": str(exc)}

    try:
        dim = get_vector_store().verify_index_dimension(create_if_missing=False)
        status["pinecone"] = {
            "ok": True,
            "index": settings.PINECONE_INDEX_NAME,
            "dimension": dim,
        }
    except Exception as exc:
        status["pinecone"] = {"ok": False, "error": str(exc)}

    try:
        status["postgresql"] = {"ok": check_database()}
    except Exception as exc:
        status["postgresql"] = {"ok": False, "error": str(exc)}

    try:
        status["s3"] = {"ok": get_s3_service().check_bucket(), "bucket": settings.S3_BUCKET}
    except Exception as exc:
        status["s3"] = {"ok": False, "error": str(exc)}

    overall = all(status[k]["ok"] for k in ("ollama", "pinecone", "postgresql", "s3"))
    status["status"] = "healthy" if overall else "degraded"
    return status


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    p: Principal = Depends(principal),
) -> dict[str, Any]:
    """Upload a document to S3, extract/chunk text (with OCR fallback), embed via Ollama, and store in Pinecone."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    content = await file.read()
    try:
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
            "s3_key": result.s3_key,
            "chunk_count": result.chunk_count,
            "embedding_model": result.embedding_model,
            "embedding_dim": result.embedding_dim,
            "status": result.status,
        }
    except Exception as exc:
        _raise_http_for_error(exc)


@app.get("/api/documents")
async def get_documents(p: Principal = Depends(principal)) -> dict[str, Any]:
    """List ingested documents from PostgreSQL."""
    try:
        docs = db_list_documents(tenant_id=p.tenant)
        return {"documents": docs}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.delete("/api/documents/{document_id}")
async def remove_document(
    document_id: str,
    p: Principal = Depends(principal),
) -> dict[str, Any]:
    """Delete a document from Pinecone, S3, and PostgreSQL."""
    try:
        doc = db_get_document(document_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")

        get_vector_store().delete_by_document_id(document_id)
        get_s3_service().delete_object(doc["s3_key"])
        db_delete_document(document_id)
        record_audit_event(
            actor=p.subject,
            tenant_id=p.tenant,
            action="document_deleted",
            detail={"document_id": document_id, "title": doc["title"]},
        )
        return {"deleted": True, "document_id": document_id}
    except HTTPException:
        raise
    except Exception as exc:
        _raise_http_for_error(exc)


@app.post("/api/chat")
async def chat(payload: ChatRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
    """Execute the RAG pipeline and return a complete grounded answer."""
    reason = classify_input(payload.question)
    if reason:
        record_audit_event(
            actor=p.subject,
            tenant_id=p.tenant,
            action="guardrail_input_blocked",
            detail={"reason": reason},
        )
        raise HTTPException(status_code=400, detail=f"Input guardrail blocked this request ({reason}).")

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
async def chat_stream(payload: ChatRequest, p: Principal = Depends(principal)) -> StreamingResponse:
    """Stream grounded RAG chat tokens as Server-Sent Events (SSE)."""
    reason = classify_input(payload.question)
    if reason:
        record_audit_event(
            actor=p.subject,
            tenant_id=p.tenant,
            action="guardrail_input_blocked",
            detail={"reason": reason},
        )
        raise HTTPException(status_code=400, detail=f"Input guardrail blocked this request ({reason}).")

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
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/sessions/{session_id}/messages")
async def session_messages(session_id: str, p: Principal = Depends(principal)) -> dict[str, Any]:
    """Return conversation history for a chat session."""
    try:
        messages = get_session_messages(session_id, tenant_id=p.tenant)
        return {"session_id": session_id, "messages": messages}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.post("/api/feedback")
async def submit_feedback(body: FeedbackRequest, p: Principal = Depends(principal)) -> dict[str, Any]:
    """Save user feedback into PostgreSQL feedback table."""
    try:
        add_feedback(rating=body.rating, note=body.note, actor=p.subject, tenant_id=p.tenant)
        return {"saved": True}
    except Exception as exc:
        _raise_http_for_error(exc)


@app.get("/api/admin/metrics")
async def admin_metrics(p: Principal = Depends(principal)) -> dict[str, Any]:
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
async def guardrail_metrics(p: Principal = Depends(principal)) -> dict[str, Any]:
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
async def list_approvals(p: Principal = Depends(principal)) -> dict[str, Any]:
    if not p.admin:
        raise HTTPException(status_code=403, detail="Admin only")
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
    p: Principal = Depends(principal),
) -> dict[str, Any]:
    if not p.admin:
        raise HTTPException(status_code=403, detail="Admin only")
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
