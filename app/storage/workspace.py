"""
Per-job scratch folders.

Whisper and FFmpeg need real files while they run. Each job gets its own
temporary folder under ``settings.work_dir``; it is removed when the job ends.
The permanent copy of every input and output lives in object storage.
"""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.config import settings


@contextmanager
def workspace(prefix: str = "job-") -> Iterator[Path]:
    """Yield a fresh scratch folder that is deleted afterwards."""
    with tempfile.TemporaryDirectory(
        prefix=prefix,
        dir=settings.work_dir,
        # Windows can keep a file locked briefly after FFmpeg exits.
        ignore_cleanup_errors=True,
    ) as folder:
        yield Path(folder)
