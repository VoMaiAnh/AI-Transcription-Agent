"""
File handling utilities
"""

import os
import re
import time
from pathlib import Path
from typing import Optional


def safe_remove_file(file_path: str, max_retries: int = 3, delay: float = 0.5) -> bool:
    """
    Safely remove a file with retries (for Windows file locking issues)

    Args:
        file_path: Path to file to remove
        max_retries: Maximum number of retry attempts
        delay: Delay between retries in seconds

    Returns:
        True if file was removed, False otherwise
    """
    path = Path(file_path)
    if not path.exists():
        return True

    for attempt in range(max_retries):
        try:
            os.remove(path)
            return True
        except (PermissionError, OSError):
            if attempt < max_retries - 1:
                time.sleep(delay)
            else:
                print(
                    f"Warning: Could not remove file {path} after {max_retries} attempts"
                )
                return False

    return False


def sanitize_filename(filename: Optional[str], fallback: str = "upload") -> str:
    """
    Return a filesystem-safe filename while preserving the final extension.

    Args:
        filename: User supplied filename
        fallback: Name to use when filename has no safe stem

    Returns:
        Sanitized filename with path separators removed
    """
    raw_name = Path(filename or fallback).name.strip()
    if not raw_name:
        raw_name = fallback

    extension = Path(raw_name).suffix.lower()
    stem = Path(raw_name).stem if extension else raw_name
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = fallback

    return f"{safe_stem}{extension}"
