"""Test 5: Full end-to-end RAG integration test (S3 + Chunk + Ollama + Pinecone + PG + Rius)."""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.aws import get_s3_service
from app.db import (
    delete_document as db_delete_document,
    delete_session as db_delete_session,
    get_document as db_get_document,
    get_session_messages,
    init_schema,
)
from app.observability import (
    get_observability_status,
    init_observability,
    shutdown_observability,
)
from app.rag import RAGPipeline
from app.vector import get_vector_store
from worker.ingest import ingest_document


def run_full_rag_integration_test() -> None:
    init_observability()
    obs_status = get_observability_status()
    assert obs_status["initialized"] is True, "Rius observability did not initialize"
    print("Rius observability initialized:", obs_status)

    init_schema()
    print("PostgreSQL schema verified.")

    doc_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    namespace = "test-rag-integration"
    s3_key = f"test-integration/{doc_id}/company_handbook.txt"

    sample_doc = (
        "Vwani Company Security & Onboarding Handbook.\n"
        "Rule 1: Every new engineer receives a YubiKey hardware token on Day 1.\n"
        "Rule 2: Production incident escalation code is PHOENIX-991.\n"
        "Rule 3: Internal AI inference runs locally via Ollama using mxbai-embed-large and qwen2.5:3b.\n"
    ).encode("utf-8")

    s3 = get_s3_service()
    vectors = get_vector_store()

    try:
        # 1. Upload to S3, extract, chunk, embed with Ollama, upsert to Pinecone, save PG record
        ingest_result = ingest_document(
            filename="company_handbook.txt",
            content=sample_doc,
            content_type="text/plain",
            document_id=doc_id,
            s3_key=s3_key,
            namespace=namespace,
            create_index_if_missing=True,
        )
        assert ingest_result.status == "ready"
        assert ingest_result.embedding_dim == 1024
        assert ingest_result.chunk_count >= 1
        print(f"Ingested document '{doc_id}' ({ingest_result.chunk_count} chunks) to S3 & Pinecone.")

        # Verify S3 object exists
        downloaded = s3.download_bytes(s3_key)
        assert downloaded == sample_doc, "S3 downloaded content mismatch"
        print("Verified S3 object upload/download.")

        # Verify PG document record
        pg_doc = db_get_document(doc_id)
        assert pg_doc is not None and pg_doc["status"] == "ready"
        print("Verified PostgreSQL document record.")

        # Wait briefly for Pinecone serverless eventual consistency
        pipeline = RAGPipeline()
        for _ in range(10):
            probe_vec = pipeline.ollama.embed_text("What is the production incident escalation code?")
            hits = vectors.query_similar(probe_vec, top_k=3, namespace=namespace)
            if any(h["document_id"] == doc_id for h in hits):
                break
            time.sleep(1.5)

        # 2. Run RAG question answering (sync)
        rag_answer = pipeline.answer_question(
            "What is the production incident escalation code in the Vwani Company Security Handbook?",
            session_id=session_id,
            namespace=namespace,
            top_k=3,
            temperature=0.0,
        )
        assert "PHOENIX-991" in rag_answer.answer, (
            f"Expected 'PHOENIX-991' in RAG answer, got: {rag_answer.answer}"
        )
        assert len(rag_answer.sources) >= 1
        print("Verified RAG sync answer:", rag_answer.answer)

        # 3. Run RAG streaming
        stream_tokens = []
        for event in pipeline.stream_answer(
            "Which hardware token does every new engineer receive on Day 1?",
            session_id=session_id,
            namespace=namespace,
            top_k=3,
            temperature=0.0,
        ):
            if event["type"] == "token":
                stream_tokens.append(event["content"])
        streamed = "".join(stream_tokens)
        assert "YubiKey" in streamed, f"Expected 'YubiKey' in streamed RAG answer, got: {streamed}"
        print("Verified RAG streaming answer:", streamed)

        # 4. Verify PostgreSQL persisted chat messages
        messages = get_session_messages(session_id)
        assert len(messages) >= 4, f"Expected >=4 chat messages in PG, got {len(messages)}"
        print(f"Verified PostgreSQL chat history ({len(messages)} messages).")

    finally:
        # Clean up ONLY test artifacts
        try:
            vectors.delete_by_document_id(doc_id, namespace=namespace)
        except Exception as exc:
            print("Cleanup warning (Pinecone):", exc)
        try:
            s3.delete_object(s3_key)
        except Exception as exc:
            print("Cleanup warning (S3):", exc)
        try:
            db_delete_document(doc_id)
            db_delete_session(session_id)
        except Exception as exc:
            print("Cleanup warning (PostgreSQL):", exc)
        shutdown_observability()
        print("Cleaned up all integration test artifacts and flushed Rius traces.")

    print("FULL RAG INTEGRATION TEST PASSED!")


if __name__ == "__main__":
    run_full_rag_integration_test()
