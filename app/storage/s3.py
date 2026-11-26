"""
S3-compatible storage backend, used with a self-hosted Garage server.

Works with any S3-compatible service; only the endpoint and keys change.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from starlette.responses import Response, StreamingResponse

from app.storage.base import (
    ObjectNotFoundError,
    content_disposition,
    guess_media_type,
    validate_key,
)

STREAM_CHUNK_SIZE = 1024 * 1024
RANGE_RE = re.compile(r"^bytes=\d*-\d*$")
NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


class S3Storage:
    """Store objects in one bucket of an S3-compatible server."""

    name = "s3"

    def __init__(
        self,
        bucket: str,
        endpoint_url: Optional[str] = None,
        region: str = "garage",
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        client: Any = None,
    ) -> None:
        self.bucket = bucket
        self.client = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=access_key_id or None,
            aws_secret_access_key=secret_access_key or None,
            # Garage serves buckets on paths, not subdomains, by default.
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
                # Fail fast when Garage is down instead of hanging a worker
                # thread for the default 60 seconds per attempt.
                connect_timeout=5,
                read_timeout=60,
            ),
        )

    def put_file(
        self, key: str, path: Path, content_type: Optional[str] = None
    ) -> None:
        self.client.upload_file(
            str(path),
            self.bucket,
            validate_key(key),
            ExtraArgs={"ContentType": content_type or guess_media_type(key)},
        )

    def put_bytes(
        self, key: str, data: bytes, content_type: Optional[str] = None
    ) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=validate_key(key),
            Body=data,
            ContentType=content_type or guess_media_type(key),
        )

    def download(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Short temporary name: Windows paths are limited to 260 characters.
        tmp = dest.with_name(f".{uuid.uuid4().hex[:12]}.part")
        try:
            self.client.download_file(self.bucket, validate_key(key), str(tmp))
            os.replace(tmp, dest)
        except ClientError as exc:
            if _error_code(exc) in NOT_FOUND_CODES:
                raise ObjectNotFoundError(key) from exc
            raise
        finally:
            if tmp.exists():
                tmp.unlink()
        return dest

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=validate_key(key))
            return True
        except ClientError as exc:
            if _error_code(exc) in NOT_FOUND_CODES:
                return False
            raise

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=validate_key(key))

    def delete_prefix(self, prefix: str) -> int:
        validate_key(prefix.rstrip("/"))
        deleted = 0
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            objects = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            if objects:
                self.client.delete_objects(
                    Bucket=self.bucket, Delete={"Objects": objects, "Quiet": True}
                )
                deleted += len(objects)
        return deleted

    def response(
        self,
        key: str,
        *,
        filename: str,
        media_type: Optional[str] = None,
        range_header: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> Response:
        """Stream an object, passing byte ranges through so video seeking works."""
        request: dict[str, Any] = {"Bucket": self.bucket, "Key": validate_key(key)}
        if range_header and RANGE_RE.match(range_header.strip()):
            request["Range"] = range_header.strip()

        try:
            obj = self.client.get_object(**request)
        except ClientError as exc:
            code = _error_code(exc)
            if code in NOT_FOUND_CODES:
                raise ObjectNotFoundError(key) from exc
            if code == "InvalidRange":
                head = self.client.head_object(Bucket=self.bucket, Key=key)
                return Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{head['ContentLength']}"},
                )
            raise

        response_headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(obj["ContentLength"]),
            "Content-Disposition": content_disposition(filename),
            **(headers or {}),
        }
        status_code = 200
        if obj.get("ContentRange"):
            status_code = 206
            response_headers["Content-Range"] = obj["ContentRange"]

        body = obj["Body"]

        def iterate() -> Iterator[bytes]:
            try:
                yield from body.iter_chunks(STREAM_CHUNK_SIZE)
            finally:
                body.close()

        return StreamingResponse(
            iterate(),
            status_code=status_code,
            media_type=media_type or guess_media_type(filename),
            headers=response_headers,
        )

    def check(self) -> bool:
        try:
            self.client.head_bucket(Bucket=self.bucket)
            return True
        except Exception:
            return False
