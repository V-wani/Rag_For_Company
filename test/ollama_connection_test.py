"""Test 1: Verify Ollama service connectivity and required local models."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.services.ollama_service import (
    OllamaModelNotFoundError,
    OllamaService,
    OllamaTimeoutError,
    OllamaUnavailableError,
)


def run_connection_tests() -> None:
    service = OllamaService()

    print(f"Checking Ollama connectivity at {service.base_url}...")
    assert service.check_connection() is True, "Ollama connection check returned False"

    models = service.list_models()
    print("Available Ollama models:", models)
    assert len(models) > 0, "No models found in local Ollama"

    service.ensure_model_available(settings.OLLAMA_EMBED_MODEL)
    print(f"Embedding model '{settings.OLLAMA_EMBED_MODEL}' is downloaded and ready.")

    service.ensure_model_available(settings.OLLAMA_CHAT_MODEL)
    print(f"Chat model '{settings.OLLAMA_CHAT_MODEL}' is downloaded and ready.")

    # Verify missing model error handling
    try:
        service.ensure_model_available("nonexistent-model-xyz:latest")
        raise AssertionError("Expected OllamaModelNotFoundError for missing model")
    except OllamaModelNotFoundError as exc:
        print("Missing-model error handled properly:", exc)

    # Verify unreachable host error handling
    unreachable = OllamaService(base_url="http://127.0.0.1:59999", timeout=5.0)
    try:
        unreachable.check_connection()
        raise AssertionError("Expected OllamaUnavailableError for unreachable Ollama server")
    except (OllamaUnavailableError, OllamaTimeoutError) as exc:
        print("Unavailable-host error handled properly:", exc)

    print("ALL OLLAMA CONNECTION TESTS PASSED!")


if __name__ == "__main__":
    run_connection_tests()
