"""
Storage interface shared by the local and S3 (Garage) backends.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path, PurePosixPath
from typing import Optional, Protocol
from urllib.parse import quote

from starlette.responses import Response


class ObjectNotFoundError(FileNotFoundError):
    """Raised when a storage key does not exist."""


MEDIA_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".srt": "application/x-subrip",
    ".vtt": "text/vtt",
}


def guess_media_type(name: str) -> str:
    """Return a media type for a filename or storage key."""
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in MEDIA_TYPES:
        return MEDIA_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(name)
    return guessed or "application/octet-stream"


def content_disposition(filename: str, disposition: str = "attachment") -> str:
    """Build a Content-Disposition header the same way Starlette's FileResponse does."""
    quoted = quote(filename)
    if quoted != filename:
        return f"{disposition}; filename*=utf-8''{quoted}"
    return f'{disposition}; filename="{filename}"'


def validate_key(key: str) -> str:
    """Reject keys that could escape the storage root."""
    if not key or key.startswith("/") or "\\" in key:
        raise ValueError(f"Invalid storage key: {key!r}")
    if any(part in {"", ".", ".."} for part in key.split("/")):
        raise ValueError(f"Invalid storage key: {key!r}")
    return key


class Storage(Protocol):
    """Operations every storage backend provides."""

    name: str

    def put_file(
        self, key: str, path: Path, content_type: Optional[str] = None
    ) -> None: ...

    def put_bytes(
        self, key: str, data: bytes, content_type: Optional[str] = None
    ) -> None: ...

    def download(self, key: str, dest: Path) -> Path: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None: ...

    def delete_prefix(self, prefix: str) -> int: ...

    def response(
        self,
        key: str,
        *,
        filename: str,
        media_type: Optional[str] = None,
        range_header: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> Response: ...

    def check(self) -> bool: ...
