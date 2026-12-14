"""Document ingestion worker: S3 upload -> text extraction -> chunking -> Ollama embeddings -> Pinecone."""

from __future__ import annotations

import io
import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.aws import S3Service, get_s3_service
from app.config import settings
from app.db import (
    create_document,
    get_document,
    list_documents,
    record_audit_event,
    update_document_status,
)
from app.observability import SpanKind, observe, start_as_current_span
from app.services.ollama_service import OllamaService, get_ollama_service
from app.vector import PineconeVectorStore, get_vector_store

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf", ".docx"} | IMAGE_EXTENSIONS
MAX_OCR_IMAGE_DIMENSION = 1600


@lru_cache(maxsize=1)
def _get_ocr_engine():
    """Lazily initialize and cache the local RapidOCR engine."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _ocr_image_bytes(image_bytes: bytes) -> str:
    """Run local OCR on raw image bytes, resizing oversized scans for speed."""
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > MAX_OCR_IMAGE_DIMENSION:
            rgb.thumbnail((MAX_OCR_IMAGE_DIMENSION, MAX_OCR_IMAGE_DIMENSION))
        result, _ = _get_ocr_engine()(np.array(rgb))
    if not result:
        return ""
    return " ".join(str(line[1]).strip() for line in result if len(line) > 1 and line[1])


class DocumentExtractionError(Exception):
    """Raised when text cannot be extracted from an uploaded document."""


@dataclass(frozen=True)
class IngestResult:
    """Result summary produced after ingesting a document."""

    document_id: str
    filename: str
    s3_key: str
    chunk_count: int
    embedding_model: str
    embedding_dim: int
    vector_ids: list[str]
    status: str


def _sanitize_filename(filename: str) -> str:
    """Strip directory traversal and unsafe control characters from uploaded filenames."""
    name = Path(filename or "").name.strip()
    cleaned = "".join(ch for ch in name if ch.isprintable() and ch not in {"/", "\\", "\x00"})
    if not cleaned:
        raise DocumentExtractionError("Invalid filename.")
    return cleaned[:180]


def validate_upload_bytes(filename: str, content: bytes) -> str:
    """Validate upload size, sanitized filename, extension, and magic-byte signature."""
    safe_name = _sanitize_filename(filename)
    if not content:
        raise DocumentExtractionError(f"Document '{safe_name}' is empty.")
    if len(content) > settings.MAX_UPLOAD_BYTES:
        raise DocumentExtractionError(
            f"Document '{safe_name}' exceeds maximum allowed size of {settings.MAX_UPLOAD_BYTES} bytes."
        )

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported file type '{ext}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf" and not content.startswith(b"%PDF-"):
        raise DocumentExtractionError(f"File '{safe_name}' is not a valid PDF header.")
    if ext == ".docx" and not content.startswith(b"PK"):
        raise DocumentExtractionError(f"File '{safe_name}' is not a valid DOCX archive.")
    return safe_name


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract plain text from TXT, MD, CSV, JSON, PDF (with OCR fallback), DOCX, or images."""
    safe_name = validate_upload_bytes(filename, content)
    ext = Path(safe_name).suffix.lower()

    if ext in {".txt", ".md", ".csv", ".json"}:
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise DocumentExtractionError(f"Unable to decode text file '{filename}'.")
    elif ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
            pages: list[str] = []
            for page_idx, page in enumerate(reader.pages):
                page_text = (page.extract_text() or "").strip()
                if len(page_text) < 20 and getattr(page, "images", None):
                    logger.info(
                        "Page %d of '%s' has no selectable text; running local OCR on %d image(s).",
                        page_idx + 1,
                        filename,
                        len(page.images),
                    )
                    ocr_parts: list[str] = []
                    for img_file in page.images:
                        extracted = _ocr_image_bytes(img_file.data)
                        if extracted:
                            ocr_parts.append(extracted)
                    if ocr_parts:
                        page_text = "\n".join(ocr_parts)
                if page_text:
                    pages.append(page_text)
            text = "\n\n".join(pages)
        except Exception as exc:
            raise DocumentExtractionError(f"Failed to read PDF '{filename}': {exc}") from exc
    elif ext in IMAGE_EXTENSIONS:
        try:
            text = _ocr_image_bytes(content)
        except Exception as exc:
            raise DocumentExtractionError(f"Failed to OCR image '{filename}': {exc}") from exc
    elif ext == ".docx":
        try:
            doc = DocxDocument(io.BytesIO(content))
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
            text = "\n\n".join(paragraphs)
        except Exception as exc:
            raise DocumentExtractionError(f"Failed to read DOCX '{filename}': {exc}") from exc
    else:
        raise DocumentExtractionError(f"Unsupported file type '{ext}'.")

    cleaned = text.strip()
    if not cleaned:
        raise DocumentExtractionError(f"No readable text extracted from '{filename}'.")
    return cleaned


def chunk_text(
    text: str,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping chunks suitable for mxbai-embed-large."""
    size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    if size < 50:
        raise ValueError("chunk_size must be at least 50 characters.")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    if len(normalized) <= size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(start + size, length)
        if end < length:
            boundary = normalized.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


@observe(name="ingest_document", kind=SpanKind.CHAIN)
def ingest_document(
    filename: str,
    content: bytes,
    *,
    content_type: str | None = None,
    document_id: str | None = None,
    tenant_id: str = "default",
    owner_sub: str = "local-user",
    allowed_groups: list[str] | None = None,
    namespace: str = "",
    s3_key: str | None = None,
    upload_to_s3: bool = True,
    create_index_if_missing: bool = True,
    s3_service: S3Service | None = None,
    ollama_service: OllamaService | None = None,
    vector_store: PineconeVectorStore | None = None,
) -> IngestResult:
    """Ingest a document end-to-end into S3, PostgreSQL, Ollama embeddings, and Pinecone."""
    doc_id = document_id or str(uuid.uuid4())
    safe_name = validate_upload_bytes(filename, content)
    target_key = s3_key or f"documents/{doc_id}/{safe_name}"

    s3 = s3_service or get_s3_service()
    ollama = ollama_service or get_ollama_service()
    vectors = vector_store or get_vector_store()

    if upload_to_s3:
        with start_as_current_span("s3_upload", kind=SpanKind.TOOL, input=target_key) as span:
            s3.upload_bytes(
                target_key,
                content,
                content_type=content_type,
                metadata={"document_id": doc_id, "filename": safe_name},
            )
            span.set_output({"s3_key": target_key, "bytes": len(content)})

    create_document(
        document_id=doc_id,
        filename=safe_name,
        s3_key=target_key,
        content_type=content_type,
        file_size=len(content),
        status="processing",
        tenant_id=tenant_id,
        owner_sub=owner_sub,
        allowed_groups=allowed_groups,
        embedding_model=ollama.embed_model,
    )

    try:
        text = extract_text_from_bytes(safe_name, content)
        chunks = chunk_text(text)
        if not chunks:
            raise DocumentExtractionError(f"Document '{safe_name}' produced zero text chunks.")

        with start_as_current_span(
            "ollama_embed_chunks",
            kind=SpanKind.EMBEDDING,
            input={"chunk_count": len(chunks), "model": ollama.embed_model},
        ) as span:
            embeddings = ollama.embed_texts(chunks)
            span.set_output({"vector_count": len(embeddings), "dim": ollama.embed_dim})

        vectors.verify_index_dimension(create_if_missing=create_index_if_missing)

        vector_records: list[dict[str, Any]] = []
        vector_ids: list[str] = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vec_id = f"{doc_id}::chunk::{idx}"
            vector_ids.append(vec_id)
            vector_records.append(
                {
                    "id": vec_id,
                    "values": embedding,
                    "metadata": {
                        "document_id": doc_id,
                        "filename": safe_name,
                        "s3_key": target_key,
                        "chunk_index": idx,
                        "chunk_total": len(chunks),
                        "embedding_model": ollama.embed_model,
                        "text": chunk,
                    },
                }
            )

        with start_as_current_span(
            "pinecone_upsert",
            kind=SpanKind.TOOL,
            input={"index": vectors.index_name, "count": len(vector_records)},
        ) as span:
            upserted = vectors.upsert_vectors(
                vector_records,
                namespace=namespace,
                create_if_missing=create_index_if_missing,
            )
            span.set_output({"upserted": upserted})

        update_document_status(
            doc_id,
            status="ready",
            chunk_count=len(chunks),
            embedding_model=ollama.embed_model,
            error_message=None,
        )
        record_audit_event(
            actor=owner_sub,
            tenant_id=tenant_id,
            action="document_ingested",
            detail={
                "document_id": doc_id,
                "filename": safe_name,
                "s3_key": target_key,
                "chunk_count": len(chunks),
                "embedding_model": ollama.embed_model,
                "embedding_dim": ollama.embed_dim,
            },
        )

        return IngestResult(
            document_id=doc_id,
            filename=safe_name,
            s3_key=target_key,
            chunk_count=len(chunks),
            embedding_model=ollama.embed_model,
            embedding_dim=ollama.embed_dim,
            vector_ids=vector_ids,
            status="ready",
        )
    except Exception as exc:
        logger.exception("Ingestion failed for document %s (%s)", doc_id, safe_name)
        update_document_status(doc_id, status="failed", error_message=str(exc))
        record_audit_event(
            action="document_ingest_failed",
            detail={"document_id": doc_id, "filename": safe_name, "error": str(exc)},
        )
        raise


def reindex_documents_from_s3(
    *,
    document_ids: list[str] | None = None,
    namespace: str = "",
    s3_service: S3Service | None = None,
    ollama_service: OllamaService | None = None,
    vector_store: PineconeVectorStore | None = None,
) -> list[IngestResult]:
    """Re-embed existing S3 documents with Ollama (mxbai-embed-large), preserving document IDs."""
    s3 = s3_service or get_s3_service()
    ollama = ollama_service or get_ollama_service()
    vectors = vector_store or get_vector_store()
    vectors.verify_index_dimension(create_if_missing=False)

    records = (
        [doc for doc_id in document_ids if (doc := get_document(doc_id)) is not None]
        if document_ids
        else list_documents(limit=1000)
    )

    results: list[IngestResult] = []
    for record in records:
        doc_id = record["id"]
        s3_key = record["s3_key"]
        filename = record.get("title") or record["filename"]
        content = s3.download_bytes(s3_key)
        vectors.delete_by_document_id(doc_id, namespace=namespace)
        result = ingest_document(
            filename=filename,
            content=content,
            document_id=doc_id,
            s3_key=s3_key,
            upload_to_s3=False,
            namespace=namespace,
            create_index_if_missing=False,
            s3_service=s3,
            ollama_service=ollama,
            vector_store=vectors,
        )
        results.append(result)
    return results
