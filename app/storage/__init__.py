"""
Storage backends for media files.

``get_storage()`` returns the backend chosen by ``settings.STORAGE_BACKEND``:
Garage (or any S3-compatible service) in normal use, the local filesystem for
tests and offline development.
"""

from typing import Optional

from app.config import settings
from app.storage.base import ObjectNotFoundError, Storage, guess_media_type
from app.storage.local import LocalStorage

_storage: Optional[Storage] = None


def get_storage() -> Storage:
    """Return the configured storage backend, creating it on first use."""
    global _storage
    if _storage is None:
        if settings.STORAGE_BACKEND == "local":
            _storage = LocalStorage(settings.local_storage_dir)
        else:
            from app.storage.s3 import S3Storage

            _storage = S3Storage(
                bucket=settings.S3_BUCKET,
                endpoint_url=settings.S3_ENDPOINT_URL,
                region=settings.S3_REGION,
                access_key_id=settings.S3_ACCESS_KEY_ID,
                secret_access_key=settings.S3_SECRET_ACCESS_KEY,
            )
    return _storage


def set_storage(storage: Optional[Storage]) -> None:
    """Replace the backend (tests) or reset it so settings are re-read."""
    global _storage
    _storage = storage


__all__ = [
    "LocalStorage",
    "ObjectNotFoundError",
    "Storage",
    "get_storage",
    "guess_media_type",
    "set_storage",
]
