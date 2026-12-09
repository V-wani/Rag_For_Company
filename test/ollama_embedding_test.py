"""Test 2: Verify Ollama mxbai-embed-large embeddings, 1024 dimensions, batching, and error handling."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.services.ollama_service import (
    OllamaInvalidEmbeddingError,
    OllamaModelNotFoundError,
    OllamaService,
)


def run_embedding_tests() -> None:
    service = OllamaService()

    # 1. Single embedding
    vec = service.embed_text("Testing my company RAG application with Ollama embeddings.")
    assert isinstance(vec, list), "Embedding must be a list"
    assert len(vec) == settings.EMBED_DIM == 1024, (
        f"Expected 1024 dimensions, got {len(vec)}"
    )
    assert all(isinstance(v, float) for v in vec), "All embedding values must be floats"
    print(f"Single embedding passed: {len(vec)} dims, first 3 values = {vec[:3]}")

    # 2. Multiple texts embedding
    texts = [
        "Company leave policy provides 20 paid vacation days per year.",
        "Remote work reimbursement covers home internet and ergonomic chairs.",
        "Engineering deployments require peer code review and CI checks.",
    ]
    vecs = service.embed_texts(texts, batch_size=2)
    assert len(vecs) == len(texts), f"Expected {len(texts)} embeddings, got {len(vecs)}"
    for idx, item in enumerate(vecs):
        assert len(item) == 1024, f"Batch item {idx} had {len(item)} dims"
        assert all(isinstance(v, float) for v in item), f"Batch item {idx} contains non-floats"
    print(f"Batch embedding passed: {len(vecs)} vectors x 1024 dims")

    # 3. Invalid inputs handling
    for invalid in ("", "   "):
        try:
            service.embed_text(invalid)
            raise AssertionError(f"Expected ValueError for invalid input {invalid!r}")
        except ValueError:
            pass

    try:
        service.embed_texts([])
        raise AssertionError("Expected ValueError for empty list")
    except ValueError:
        pass

    try:
        service.embed_texts(["valid text", "   "])
        raise AssertionError("Expected ValueError for list containing blank text")
    except ValueError:
        pass

    # 4. Dimension mismatch validation
    bad_dim_service = OllamaService(embed_dim=512)
    try:
        bad_dim_service.embed_text("Dimension check")
        raise AssertionError("Expected OllamaInvalidEmbeddingError for wrong dimension expectation")
    except OllamaInvalidEmbeddingError as exc:
        print("Dimension validation error handled properly:", exc)

    # 5. Missing embedding model handling
    missing_model_service = OllamaService(embed_model="missing-embed-model:latest")
    try:
        missing_model_service.embed_text("Missing model check")
        raise AssertionError("Expected OllamaModelNotFoundError")
    except OllamaModelNotFoundError as exc:
        print("Missing embedding model error handled properly:", exc)

    print("ALL OLLAMA EMBEDDING TESTS PASSED!")


if __name__ == "__main__":
    run_embedding_tests()
