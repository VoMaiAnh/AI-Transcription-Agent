"""
Local filesystem storage backend.

Used by tests and for offline development. Keys map to paths under one root
folder, and every write is atomic (write to a temporary name, then rename).
"""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Optional

from starlette.responses import FileResponse, Response

from app.storage.base import ObjectNotFoundError, guess_media_type, validate_key


class LocalStorage:
    """Store objects as files below a root directory."""

    name = "local"

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / validate_key(key)).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Invalid storage key: {key!r}")
        return path

    def _atomic_write(self, target: Path, writer: Callable[[Path], object]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Short temporary name: Windows paths are limited to 260 characters.
        tmp = target.with_name(f".{uuid.uuid4().hex[:12]}.part")
        try:
            writer(tmp)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()

    def put_file(
        self, key: str, path: Path, content_type: Optional[str] = None
    ) -> None:
        self._atomic_write(self._path(key), lambda tmp: shutil.copyfile(path, tmp))

    def put_bytes(
        self, key: str, data: bytes, content_type: Optional[str] = None
    ) -> None:
        self._atomic_write(self._path(key), lambda tmp: tmp.write_bytes(data))

    def download(self, key: str, dest: Path) -> Path:
        source = self._path(key)
        if not source.is_file():
            raise ObjectNotFoundError(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        return dest

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path.is_file():
            path.unlink()

    def delete_prefix(self, prefix: str) -> int:
        folder = self._path(prefix.rstrip("/"))
        if not folder.exists():
            return 0
        if folder.is_file():
            folder.unlink()
            return 1
        count = sum(1 for item in folder.rglob("*") if item.is_file())
        shutil.rmtree(folder, ignore_errors=True)
        return count

    def response(
        self,
        key: str,
        *,
        filename: str,
        media_type: Optional[str] = None,
        range_header: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> Response:
        # FileResponse reads the Range header from the request itself.
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFoundError(key)
        return FileResponse(
            path=path,
            media_type=media_type or guess_media_type(filename),
            filename=filename,
            headers=headers,
        )

    def check(self) -> bool:
        return self.root.is_dir() and os.access(self.root, os.W_OK)
