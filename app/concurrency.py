"""
Concurrency controls for blocking work (fix for bug C2).

Blocking calls (model inference, FFmpeg, database and storage I/O) run in
worker threads so the event loop stays free. Two guards keep that safe:

- ``heavy_job()`` limits how many CPU-heavy jobs run at once
  (``settings.MAX_CONCURRENT_JOBS``, default 1). Running several Whisper or
  FFmpeg jobs in parallel on one machine makes each of them slower and can run
  out of memory. The guard is re-entrant per thread, so a dub job that calls
  TTS for each segment does not wait on itself.
- ``project_lock(id)`` serialises read-modify-save sequences on one
  transcription record. Records are stored as whole documents, so without it
  two requests for the same project could overwrite each other's changes.

Lock order: always take ``project_lock`` before ``heavy_job``. Code inside
``heavy_job`` must never take a project lock.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from app.config import settings

_job_slots = threading.BoundedSemaphore(max(1, settings.MAX_CONCURRENT_JOBS))
_thread_state = threading.local()

_project_locks: dict[str, threading.Lock] = {}
_project_locks_guard = threading.Lock()


@contextmanager
def heavy_job() -> Iterator[None]:
    """Hold one CPU-heavy job slot. Nested use in the same thread is free."""
    depth = getattr(_thread_state, "depth", 0)
    if depth == 0:
        _job_slots.acquire()
    _thread_state.depth = depth + 1
    try:
        yield
    finally:
        _thread_state.depth -= 1
        if _thread_state.depth == 0:
            _job_slots.release()


@contextmanager
def project_lock(project_id: str) -> Iterator[None]:
    """Serialise changes to one transcription record."""
    with _project_locks_guard:
        lock = _project_locks.setdefault(project_id, threading.Lock())
    with lock:
        yield
