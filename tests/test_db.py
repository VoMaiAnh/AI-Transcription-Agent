from pathlib import Path

import pytest

from app.config import settings
from app.db import check_db
from app.models.tts import TTSCacheEntry
from app.records import (
    delete_tts_record,
    save_transcription,
    transcription_cache,
    tts_cache,
)
from app.storage import get_storage

REPO_UPLOADS = (Path(__file__).resolve().parent.parent / "uploads").resolve()


def test_tests_never_touch_the_real_archive():
    """Regression test for C9."""
    assert Path(settings.UPLOAD_DIR).resolve() != REPO_UPLOADS
    assert settings.DATABASE_URL.startswith("sqlite:///")
    assert settings.STORAGE_BACKEND == "local"
    assert not settings.local_storage_dir.resolve().is_relative_to(REPO_UPLOADS)


def test_database_is_reachable():
    assert check_db() is True


def test_record_store_round_trip_and_update():
    save_transcription({"id": "a", "filename": "a.mp4", "created_at": "2026-01-01T00:00:00"})

    record = transcription_cache["a"]
    record["result"] = {"text": "hi"}
    save_transcription(record)

    assert transcription_cache["a"]["result"] == {"text": "hi"}
    assert len(transcription_cache) == 1
    assert "a" in transcription_cache
    assert transcription_cache.get("missing") is None


def test_reads_return_copies_until_saved():
    save_transcription({"id": "a", "filename": "a.mp4", "created_at": "2026-01-01T00:00:00"})

    record = transcription_cache["a"]
    record["filename"] = "changed.mp4"

    assert transcription_cache["a"]["filename"] == "a.mp4"


def test_all_returns_newest_first():
    save_transcription({"id": "old", "created_at": "2026-01-01T00:00:00"})
    save_transcription({"id": "new", "created_at": "2026-03-01T00:00:00"})
    save_transcription({"id": "mid", "created_at": "2026-02-01T00:00:00"})

    assert [item["id"] for item in transcription_cache.all()] == ["new", "mid", "old"]
    assert list(transcription_cache) == ["new", "mid", "old"]


def test_delete_missing_record_raises_key_error():
    with pytest.raises(KeyError):
        del transcription_cache["missing"]


def test_tts_store_round_trip_and_delete_removes_audio():
    get_storage().put_bytes("tts/t1.wav", b"RIFF")
    tts_cache["t1"] = TTSCacheEntry(
        id="t1",
        text="Hello",
        model="Supertone/supertonic-3",
        voice="M1",
        speed=1.0,
        pitch=1.0,
        language="en",
        duration=1.5,
        sample_rate=44100,
        created_at="2026-01-01T00:00:00",
        file_key="tts/t1.wav",
    )

    entry = tts_cache["t1"]
    assert isinstance(entry, TTSCacheEntry)
    assert entry.file_key == "tts/t1.wav"

    delete_tts_record("t1")

    assert "t1" not in tts_cache
    assert not get_storage().exists("tts/t1.wav")
