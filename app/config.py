"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache  
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for Ollama, AWS S3, Pinecone, PostgreSQL, and Rius."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ==================================
    # OLLAMA AI CONFIGURATION
    # ==================================
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    EMBEDDING_PROVIDER: str = "ollama"
    OLLAMA_EMBED_MODEL: str = "mxbai-embed-large"
    EMBED_DIM: int = Field(default=1024, ge=1)

    CHAT_PROVIDER: str = "ollama"
    OLLAMA_CHAT_MODEL: str = "qwen2.5:3b"
    OLLAMA_TEMPERATURE: float = Field(default=0.3, ge=0.0, le=2.0)
    OLLAMA_NUM_PREDICT: int = Field(default=1024, ge=1)
    OLLAMA_TIMEOUT: float = Field(default=120.0, gt=0.0)

    # ==================================
    # AWS S3 CONFIGURATION
    # ==================================
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_REGION: str = "ap-southeast-2"
    S3_BUCKET: str = ""

    # ==================================
    # PINECONE CONFIGURATION
    # ==================================
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "vwani-rag-index"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"

    # ==================================
    # POSTGRESQL CONFIGURATION
    # ==================================
    DATABASE_URL: str = ""

    # ==================================
    # RIUS OBSERVABILITY
    # ==================================
    RIUS_API_KEY: str = ""
    RIUS_SERVICE_NAME: str = "vwani-rag-ai"
    RIUS_DISABLED: bool = False
    RIUS_CAPTURE_CONTENT: bool = False

    # ==================================
    # RAG PIPELINE SETTINGS
    # ==================================
    CHUNK_SIZE: int = Field(default=800, ge=100)
    CHUNK_OVERLAP: int = Field(default=150, ge=0)
    TOP_K: int = Field(default=5, ge=1, le=50)

    @field_validator("EMBEDDING_PROVIDER", "CHAT_PROVIDER")
    @classmethod
    def validate_ollama_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized != "ollama":
            raise ValueError(
                f"Unsupported AI provider '{value}'. Only 'ollama' is configured; "
                "AWS Bedrock fallback is disabled."
            )
        return normalized

    @field_validator(
        "OLLAMA_BASE_URL",
        "OLLAMA_EMBED_MODEL",
        "OLLAMA_CHAT_MODEL",
        "AWS_REGION",
        "S3_BUCKET",
        "PINECONE_INDEX_NAME",
        "PINECONE_CLOUD",
        "PINECONE_REGION",
        "RIUS_SERVICE_NAME",
    )
    @classmethod
    def strip_strings(cls, value: str) -> str:
        return value.strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


settings = get_settings()
