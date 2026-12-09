"""Service layer package."""

from app.services.ollama_service import (
    OllamaChatResult,
    OllamaError,
    OllamaGenerationError,
    OllamaInvalidEmbeddingError,
    OllamaModelNotFoundError,
    OllamaService,
    OllamaTimeoutError,
    OllamaUnavailableError,
    get_ollama_service,
)

__all__ = [
    "OllamaChatResult",
    "OllamaError",
    "OllamaGenerationError",
    "OllamaInvalidEmbeddingError",
    "OllamaModelNotFoundError",
    "OllamaService",
    "OllamaTimeoutError",
    "OllamaUnavailableError",
    "get_ollama_service",
]
