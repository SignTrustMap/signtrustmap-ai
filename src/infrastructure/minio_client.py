from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

import boto3
from botocore.client import Config
from loguru import logger

from src.core.config import settings


class MinIOClient:
    """Small S3-compatible adapter used by the inference engine."""

    _CATALOG_PREFIXES = ("support_shots/", "representative/", "svg/")
    _KNOWN_BUCKETS = (
        "stm-catalog-images",
        "stm-sign-crops",
        "stm-raw-videos",
        "stm-gpx-logs",
        "stm-revalidation-evidence",
    )

    def __init__(self) -> None:
        self._s3_client = None

    def _get_endpoint_url(self) -> str:
        endpoint = (settings.MINIO_ENDPOINT or "").strip().rstrip("/")
        if not endpoint:
            raise RuntimeError("MinIO endpoint must be configured")
        if not endpoint.startswith(("http://", "https://")):
            scheme = "https" if settings.MINIO_SECURE else "http"
            endpoint = f"{scheme}://{endpoint}"
        return endpoint

    def resolve_s3_location(self, s3_key: str) -> Tuple[str, str]:
        clean = (s3_key or "").strip()
        if not clean:
            raise ValueError("s3_key must be a non-empty string")
        if clean.startswith(("http://", "https://")):
            path = urlparse(clean).path.lstrip("/")
            parts = path.split("/", 1)
            if len(parts) == 2:
                return parts[0], parts[1]
            return settings.MINIO_OUTPUT_BUCKET, path
        clean = clean.lstrip("/")
        parts = clean.split("/", 1)
        if len(parts) == 2 and parts[0] in self._KNOWN_BUCKETS:
            return parts[0], parts[1]
        if clean.startswith(self._CATALOG_PREFIXES):
            return settings.MINIO_CATALOG_BUCKET, clean
        return settings.MINIO_OUTPUT_BUCKET, clean

    def build_public_url(self, s3_key: str) -> str:
        bucket, object_key = self.resolve_s3_location(s3_key)
        endpoint = self._get_endpoint_url()
        return f"{endpoint}/{bucket}/{object_key}"

    def is_configured(self) -> bool:
        return bool(settings.MINIO_ENDPOINT and settings.MINIO_ACCESS_KEY and settings.MINIO_SECRET_KEY)

    def _get_client(self):
        if not self.is_configured():
            raise RuntimeError("MinIO credentials and endpoint must be configured")

        if self._s3_client is None:
            endpoint = settings.MINIO_ENDPOINT or ""
            if not endpoint.startswith(("http://", "https://")):
                scheme = "https" if settings.MINIO_SECURE else "http"
                endpoint = f"{scheme}://{endpoint}"
            logger.debug(f"Initializing MinIO S3 client connection to {endpoint}")
            self._s3_client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=settings.MINIO_ACCESS_KEY,
                aws_secret_access_key=settings.MINIO_SECRET_KEY,
                config=Config(signature_version="s3v4"),
                region_name="us-east-1",
            )
        return self._s3_client

    def upload_file(
        self,
        local_file_path: str,
        object_name: str,
        bucket_name: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        s3 = self._get_client()
        bucket = bucket_name or settings.MINIO_OUTPUT_BUCKET

        logger.info(f"Uploading file '{local_file_path}' to MinIO: '{bucket}/{object_name}'")

        try:
            extra_args = {"ContentType": content_type} if content_type else None
            kwargs = {"ExtraArgs": extra_args} if extra_args else {}
            s3.upload_file(local_file_path, bucket, object_name, **kwargs)
            storage_key = f"{bucket}/{object_name}"
            logger.info(f"Successfully uploaded to MinIO: {storage_key}")
            return True, storage_key
        except Exception as e:
            logger.warning(f"MinIO upload failed: {e}")
            return False, None

    def download_file(self, bucket_name: str, object_name: str, local_file_path: str) -> bool:
        s3 = self._get_client()
        logger.info(f"Downloading file '{bucket_name}/{object_name}' to '{local_file_path}'")

        try:
            Path(local_file_path).parent.mkdir(parents=True, exist_ok=True)
            try:
                response = s3.get_object(Bucket=bucket_name, Key=object_name)
                with open(local_file_path, "wb") as f:
                    for chunk in response["Body"].iter_chunks(chunk_size=1024 * 1024):
                        f.write(chunk)
            except Exception:
                s3.download_file(bucket_name, object_name, local_file_path)
            logger.debug(f"Successfully downloaded '{object_name}' to '{local_file_path}'")
            return True
        except Exception as e:
            logger.error(f"Failed to download '{bucket_name}/{object_name}' from MinIO: {e}")
            return False

    def get_object_bytes(self, s3_key: str) -> Optional[bytes]:
        try:
            bucket_name, object_name = self.resolve_s3_location(s3_key)
            s3 = self._get_client()
            response = s3.get_object(Bucket=bucket_name, Key=object_name)
            return response["Body"].read()
        except Exception as e:
            logger.warning(f"Failed to read '{s3_key}' bytes from MinIO: {e}")
            return None

    def list_bucket_keys(self, bucket_name: str, prefix: str = "") -> Optional[set]:
        if not self.is_configured():
            return None
        try:
            s3 = self._get_client()
            paginator = s3.get_paginator("list_objects_v2")
            keys = set()
            for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
                for obj in page.get("Contents", []):
                    keys.add(obj["Key"])
            return keys
        except Exception as e:
            logger.warning(f"Failed to list keys in '{bucket_name}/{prefix}': {e}")
            return None

    def delete_object(self, s3_key: str) -> bool:
        if not self.is_configured():
            return False
        try:
            bucket_name, object_name = self.resolve_s3_location(s3_key)
            s3 = self._get_client()
            s3.delete_object(Bucket=bucket_name, Key=object_name)
            logger.info(f"Deleted object from MinIO: '{bucket_name}/{object_name}'")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete '{s3_key}' from MinIO: {e}")
            return False


minio_client = MinIOClient()
