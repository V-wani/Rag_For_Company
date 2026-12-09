"""Test 4: Verify Ollama embeddings + Pinecone 1024-dim storage, search, and cleanup."""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.ollama_service import OllamaService
from app.vector import PineconeVectorStore


def run_pinecone_ollama_test() -> None:
    ollama = OllamaService()
    vectors = PineconeVectorStore()

    dim = vectors.verify_index_dimension(create_if_missing=True)
    assert dim == 1024, f"Expected Pinecone index dimension 1024, got {dim}"
    print(f"Verified Pinecone index '{vectors.index_name}' dimension = {dim}")

    test_id = f"test-vec-{uuid.uuid4()}"
    test_namespace = "test-ollama-verification"
    sample_text = "Vwani Company Policy: Quarterly town halls occur on the first Friday of each quarter."

    embedding = ollama.embed_text(sample_text)
    assert len(embedding) == 1024

    try:
        upserted = vectors.upsert_vectors(
            [
                {
                    "id": test_id,
                    "values": embedding,
                    "metadata": {
                        "document_id": "test-doc",
                        "filename": "policy_test.txt",
                        "text": sample_text,
                        "embedding_model": ollama.embed_model,
                    },
                }
            ],
            namespace=test_namespace,
        )
        assert upserted == 1
        print(f"Upserted test vector '{test_id}' into namespace '{test_namespace}'.")

        query_vec = ollama.embed_text("When do quarterly town halls occur?")
        matches = []
        for _ in range(10):
            matches = vectors.query_similar(query_vec, top_k=3, namespace=test_namespace)
            if any(m["id"] == test_id for m in matches):
                break
            time.sleep(1.5)

        assert any(m["id"] == test_id for m in matches), (
            f"Test vector '{test_id}' not found in Pinecone similarity results: {matches}"
        )
        top = next(m for m in matches if m["id"] == test_id)
        print(f"Retrieved test vector '{test_id}' with score={top['score']:.4f}")
    finally:
        vectors.delete_vectors([test_id], namespace=test_namespace)
        print(f"Cleaned up test vector '{test_id}' from namespace '{test_namespace}'.")

    print("ALL PINECONE + OLLAMA TESTS PASSED!")


if __name__ == "__main__":
    run_pinecone_ollama_test()
