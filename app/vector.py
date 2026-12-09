"""Pinecone vector database service with strict 1024-dimension verification."""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any

from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import PineconeException

from app.config import settings

logger = logging.getLogger(__name__)


class PineconeVectorError(Exception):
    """Raised when a Pinecone operation fails."""


class PineconeDimensionMismatchError(PineconeVectorError):
    """Raised when the existing Pinecone index dimension does not match EMBED_DIM."""


class PineconeVectorStore:
    """Manage Pinecone index validation, vector upserts, similarity queries, and deletions."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        index_name: str | None = None,
        expected_dim: int | None = None,
        cloud: str | None = None,
        region: str | None = None,
    ) -> None:
        self.api_key = (api_key or settings.PINECONE_API_KEY).strip()
        self.index_name = (index_name or settings.PINECONE_INDEX_NAME).strip()
        self.expected_dim = expected_dim if expected_dim is not None else settings.EMBED_DIM
        self.cloud = (cloud or settings.PINECONE_CLOUD).strip()
        self.region = (region or settings.PINECONE_REGION).strip()

        if not self.api_key:
            raise PineconeVectorError("PINECONE_API_KEY is not configured in environment.")
        if not self.index_name:
            raise PineconeVectorError("PINECONE_INDEX_NAME is not configured in environment.")

        self._pc = Pinecone(api_key=self.api_key)
        self._verified = False
        self._index: Any | None = None

    def index_exists(self) -> bool:
        """Return True if the configured Pinecone index exists."""
        try:
            indexes = [idx.name for idx in self._pc.list_indexes()]
            return self.index_name in indexes
        except PineconeException as exc:
            raise PineconeVectorError(f"Failed to list Pinecone indexes: {exc}") from exc

    def verify_index_dimension(self, *, create_if_missing: bool = False) -> int:
        """Verify the index exists and has the expected 1024 dimensions.

        Never deletes or modifies an existing index automatically.
        """
        try:
            exists = self.index_exists()
            if not exists:
                if not create_if_missing:
                    raise PineconeVectorError(
                        f"Pinecone index '{self.index_name}' does not exist. "
                        f"Create it with dimension={self.expected_dim} and metric='cosine'."
                    )
                logger.info(
                    "Creating missing Pinecone index '%s' (dimension=%d, cloud=%s, region=%s)",
                    self.index_name,
                    self.expected_dim,
                    self.cloud,
                    self.region,
                )
                self._pc.create_index(
                    name=self.index_name,
                    dimension=self.expected_dim,
                    metric="cosine",
                    spec=ServerlessSpec(cloud=self.cloud, region=self.region),
                )
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    desc = self._pc.describe_index(self.index_name)
                    if getattr(desc, "status", None) and getattr(desc.status, "ready", False):
                        break
                    time.sleep(1.5)

            desc = self._pc.describe_index(self.index_name)
            actual_dim = int(desc.dimension)
            if actual_dim != self.expected_dim:
                raise PineconeDimensionMismatchError(
                    f"Pinecone index '{self.index_name}' has dimension {actual_dim}, "
                    f"but Ollama model '{settings.OLLAMA_EMBED_MODEL}' requires {self.expected_dim}. "
                    "Existing index was NOT modified or deleted automatically. "
                    "Please migrate/recreate the index manually and re-index documents."
                )

            self._verified = True
            return actual_dim
        except PineconeVectorError:
            raise
        except PineconeException as exc:
            raise PineconeVectorError(
                f"Failed to verify Pinecone index '{self.index_name}': {exc}"
            ) from exc

    def _get_index(self, *, create_if_missing: bool = False) -> Any:
        if not self._verified:
            self.verify_index_dimension(create_if_missing=create_if_missing)
        if self._index is None:
            self._index = self._pc.Index(self.index_name)
        return self._index

    def describe_stats(self) -> dict[str, Any]:
        """Return index statistics as a plain dictionary."""
        index = self._get_index(create_if_missing=False)
        try:
            stats = index.describe_index_stats()
            return stats.to_dict() if hasattr(stats, "to_dict") else dict(stats)
        except PineconeException as exc:
            raise PineconeVectorError(f"Failed to describe Pinecone stats: {exc}") from exc

    def _validate_vector_values(self, values: list[float]) -> None:
        if len(values) != self.expected_dim:
            raise PineconeDimensionMismatchError(
                f"Vector has {len(values)} dimensions; expected {self.expected_dim}."
            )

    def upsert_vectors(
        self,
        vectors: list[dict[str, Any]],
        *,
        namespace: str = "",
        batch_size: int = 100,
        create_if_missing: bool = False,
    ) -> int:
        """Validate dimensions and upsert vectors into Pinecone in batches."""
        if not vectors:
            return 0

        for item in vectors:
            self._validate_vector_values(item["values"])

        index = self._get_index(create_if_missing=create_if_missing)
        total = 0
        try:
            for start in range(0, len(vectors), batch_size):
                batch = vectors[start : start + batch_size]
                index.upsert(vectors=batch, namespace=namespace)
                total += len(batch)
            return total
        except PineconeException as exc:
            raise PineconeVectorError(f"Pinecone upsert failed: {exc}") from exc

    def query_similar(
        self,
        vector: list[float],
        *,
        top_k: int = 5,
        namespace: str = "",
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run a similarity search against Pinecone and return normalized matches."""
        self._validate_vector_values(vector)
        index = self._get_index(create_if_missing=False)
        try:
            response = index.query(
                vector=vector,
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
                filter=filter_metadata,
            )
        except PineconeException as exc:
            raise PineconeVectorError(f"Pinecone query failed: {exc}") from exc

        matches: list[dict[str, Any]] = []
        for match in getattr(response, "matches", []) or []:
            metadata = dict(getattr(match, "metadata", None) or {})
            matches.append(
                {
                    "id": str(getattr(match, "id", "")),
                    "score": float(getattr(match, "score", 0.0)),
                    "metadata": metadata,
                    "text": str(metadata.get("text", "")),
                    "filename": str(metadata.get("filename", "")),
                    "document_id": str(metadata.get("document_id", "")),
                    "chunk_index": metadata.get("chunk_index"),
                }
            )
        return matches

    def delete_vectors(self, ids: list[str], *, namespace: str = "") -> None:
        """Delete specific vector IDs from Pinecone."""
        if not ids:
            return
        index = self._get_index(create_if_missing=False)
        try:
            index.delete(ids=ids, namespace=namespace)
        except PineconeException as exc:
            raise PineconeVectorError(f"Pinecone delete failed: {exc}") from exc

    def delete_by_document_id(self, document_id: str, *, namespace: str = "") -> None:
        """Delete all vectors associated with a document_id metadata filter."""
        if not document_id:
            return
        index = self._get_index(create_if_missing=False)
        try:
            index.delete(filter={"document_id": {"$eq": document_id}}, namespace=namespace)
        except PineconeException as exc:
            raise PineconeVectorError(
                f"Pinecone metadata delete failed for document '{document_id}': {exc}"
            ) from exc


@lru_cache(maxsize=1)
def get_vector_store() -> PineconeVectorStore:
    """Return a cached singleton PineconeVectorStore instance."""
    return PineconeVectorStore()
