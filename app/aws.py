"""AWS S3 service for document storage only (AI inference uses local Ollama)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from app.config import settings


class S3StorageError(Exception):
    """Raised when an AWS S3 storage operation fails."""


@lru_cache(maxsize=1)
def s3_client():
    """Return a cached boto3 S3 client."""
    if bool(settings.AWS_ACCESS_KEY_ID.strip()) != bool(settings.AWS_SECRET_ACCESS_KEY.strip()):
        raise ValueError("Set both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or neither.")

    options: dict[str, Any] = {
        "region_name": settings.AWS_REGION,
        "config": BotoConfig(retries={"mode": "standard", "total_max_attempts": 3}),
    }
    if settings.AWS_ACCESS_KEY_ID.strip() and settings.AWS_SECRET_ACCESS_KEY.strip():
        options.update(
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID.strip(),
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY.strip(),
        )
    return boto3.client("s3", **options)


class S3Service:
    """Simple wrapper around AWS S3 for uploading, downloading, listing, and deleting files."""

    def __init__(self, *, bucket: str | None = None) -> None:
        self.bucket = (bucket or settings.S3_BUCKET).strip()
        if not self.bucket:
            raise S3StorageError("S3_BUCKET is not configured in environment.")
        self._client = s3_client()

    def check_bucket(self) -> bool:
        try:
            self._client.head_bucket(Bucket=self.bucket)
            return True
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(f"S3 bucket check failed for '{self.bucket}': {exc}") from exc

    def upload_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        if not key or not key.strip():
            raise ValueError("S3 object key must be non-empty.")
        if not data:
            raise ValueError("Cannot upload empty file bytes to S3.")

        extra_args: dict[str, Any] = {}
        if content_type:
            extra_args["ContentType"] = content_type
        if metadata:
            extra_args["Metadata"] = {str(k): str(v) for k, v in metadata.items()}

        try:
            self._client.put_object(Bucket=self.bucket, Key=key, Body=data, **extra_args)
            return key
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(f"Failed to upload '{key}' to S3: {exc}") from exc

    def download_bytes(self, key: str) -> bytes:
        if not key or not key.strip():
            raise ValueError("S3 object key must be non-empty.")
        try:
            return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(f"Failed to download '{key}' from S3: {exc}") from exc

    def delete_object(self, key: str) -> None:
        if not key or not key.strip():
            raise ValueError("S3 object key must be non-empty.")
        try:
            self._client.delete_object(Bucket=self.bucket, Key=key)
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(f"Failed to delete '{key}' from S3: {exc}") from exc

    def list_objects(self, prefix: str = "", *, max_keys: int = 1000) -> list[dict[str, Any]]:
        try:
            response = self._client.list_objects_v2(
                Bucket=self.bucket, Prefix=prefix, MaxKeys=max_keys
            )
            return [
                {
                    "key": obj["Key"],
                    "size": obj["Size"],
                    "last_modified": obj["LastModified"].isoformat(),
                }
                for obj in response.get("Contents", [])
            ]
        except (ClientError, BotoCoreError) as exc:
            raise S3StorageError(f"Failed to list objects in S3: {exc}") from exc


@lru_cache(maxsize=1)
def get_s3_service() -> S3Service:
    """Return a cached singleton S3Service instance."""
    return S3Service()
