"""
Shared test setup.

Fix for bug C9: tests used to write into the real ``uploads/`` archive because
settings were read at import time. Everything below runs before any ``app``
module is imported, so the app only ever sees a throwaway folder, a throwaway
SQLite database and the local storage backend. Environment variables take
priority over the project's ``.env`` file in pydantic-settings.
"""

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

TEST_ROOT = Path(tempfile.mkdtemp(prefix="syncra-tests-"))

os.environ["UPLOAD_DIR"] = str(TEST_ROOT / "uploads")
os.environ["DATABASE_URL"] = f"sqlite:///{(TEST_ROOT / 'syncra-test.db').as_posix()}"
os.environ["STORAGE_BACKEND"] = "local"
os.environ["LOCAL_STORAGE_DIR"] = str(TEST_ROOT / "storage")
os.environ["WORK_DIR"] = str(TEST_ROOT / "work")

# Heavy ML packages are not needed by these tests.
sys.modules.setdefault(
    "torch",
    types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
)
sys.modules.setdefault("whisper", types.SimpleNamespace())

from app.config import settings  # noqa: E402
from app.db import get_engine, init_db, metadata  # noqa: E402
from app.storage import set_storage  # noqa: E402

REPO_UPLOADS = (Path(__file__).resolve().parent.parent / "uploads").resolve()

if Path(settings.UPLOAD_DIR).resolve() == REPO_UPLOADS:
    raise RuntimeError("Tests must never run against the real uploads folder")


@pytest.fixture(autouse=True)
def isolated_state():
    """Give every test empty tables and an empty storage folder."""
    set_storage(None)
    init_db()
    yield
    with get_engine().begin() as conn:
        for table in reversed(metadata.sorted_tables):
            conn.execute(table.delete())
    shutil.rmtree(settings.local_storage_dir, ignore_errors=True)
    set_storage(None)


def pytest_sessionfinish(session, exitstatus):
    get_engine().dispose()
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
