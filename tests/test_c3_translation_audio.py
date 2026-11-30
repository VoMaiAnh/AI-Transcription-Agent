"""
Regression tests for bug C3: translated dub audio used to be saved in the TTS
folder, and the app then "recovered" it as a phantom TTS history entry.
"""

import importlib.util
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.records import delete_transcription_record, save_transcription, tts_cache
from app.routers import transcription as transcription_router
from app.routers import tts as tts_router
from app.services import translation_service
from app.storage import get_storage

PROJECT_ID = "4a1d59a2-ada4-4ead-a0c1-05808d43a089"
SAMPLE_RATE = 44100


def _fake_synthesize(text, model_name, voice, speed, pitch, language, instruction=None):
    tone = 0.2 * np.sin(np.linspace(0, 2 * np.pi * 220, SAMPLE_RATE // 2))
    return tone.astype(np.float32), SAMPLE_RATE, 0.5


def _project_with_spanish_translation() -> dict:
    return {
        "id": PROJECT_ID,
        "filename": "clip.mp4",
        "created_at": "2026-01-01T00:00:00",
        "is_video": True,
        "result": {
            "text": "Hello",
            "language": "en",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hello"}],
        },
        "subtitle_paths": {},
        "media_paths": {},
        "translations": {
            "es": {
                "language": "es",
                "source_language": "en",
                "model": "test",
                "text": "Hola",
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hola"}],
                "created_at": "2026-01-01T00:00:00",
            }
        },
    }


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(translation_service, "synthesize_audio", _fake_synthesize)
    app = FastAPI()
    app.include_router(transcription_router.router)
    app.include_router(tts_router.router)
    return TestClient(app)


def test_translated_audio_is_stored_under_the_project(monkeypatch):
    monkeypatch.setattr(translation_service, "synthesize_audio", _fake_synthesize)
    project = _project_with_spanish_translation()

    translation = translation_service.generate_translation_tts_audio(
        transcription_id=PROJECT_ID, transcription=project, target_language="es"
    )

    expected_key = f"projects/{PROJECT_ID}/audio/translation_es.wav"
    assert translation["tts_audio_path"] == expected_key
    assert get_storage().exists(expected_key)
    assert not (settings.local_storage_dir / "tts").exists()
    assert len(tts_cache) == 0


def test_generating_translated_audio_adds_no_tts_history_entry(client):
    save_transcription(_project_with_spanish_translation())

    generated = client.post(
        f"/api/v1/transcription/{PROJECT_ID}/translate/tts",
        data={"target_language": "es"},
    )
    history = client.get("/api/v1/tts/list").json()
    audio = client.get(f"/api/v1/transcription/{PROJECT_ID}/translation/es/audio")

    assert generated.status_code == 200, generated.text
    assert history == {"results": [], "total": 0}
    assert audio.status_code == 200
    assert audio.content[:4] == b"RIFF"


def test_deleting_the_project_removes_its_translated_audio(monkeypatch):
    monkeypatch.setattr(translation_service, "synthesize_audio", _fake_synthesize)
    project = _project_with_spanish_translation()
    translation_service.generate_translation_tts_audio(
        transcription_id=PROJECT_ID, transcription=project, target_language="es"
    )
    save_transcription(project)

    delete_transcription_record(PROJECT_ID)

    assert not get_storage().exists(f"projects/{PROJECT_ID}/audio/translation_es.wav")


# --- Legacy data: the migration must drop the phantom and repair the rest ---


def _load_migration_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "migrate_legacy_archive.py"
    spec = importlib.util.spec_from_file_location("migrate_legacy_archive", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wav(path: Path, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(b"\x00\x00" * int(SAMPLE_RATE * seconds))


def _legacy_tts_entry(tts_id: str) -> dict:
    return {
        "id": tts_id,
        "text": f"Recovered TTS audio: {tts_id}.wav",
        "model": "Recovered from uploads",
        "voice": "unknown",
        "speed": 1.0,
        "pitch": 1.0,
        "language": None,
        "instruction": None,
        "duration": 0,
        "sample_rate": 0,
        "created_at": "2026-06-05T05:37:00",
    }


def test_migration_skips_phantom_and_repairs_recovered_entries():
    migrate = _load_migration_module()
    legacy_tts = Path(settings.UPLOAD_DIR) / "tts"
    real_id = "33298c59-ff4e-4214-8490-89fb7c97ae04"
    phantom_id = f"{PROJECT_ID}_translation_es"
    _write_wav(legacy_tts / f"{real_id}.wav", seconds=1.5)
    _write_wav(legacy_tts / f"{phantom_id}.wav", seconds=1.0)
    (Path(settings.UPLOAD_DIR) / "tts_index.json").write_text(
        json.dumps([_legacy_tts_entry(real_id), _legacy_tts_entry(phantom_id)]),
        encoding="utf-8",
    )

    migration = migrate.Migration(dry_run=False, force=False)
    for entry in migrate.load_index("tts_index.json"):
        migration.migrate_tts(entry)

    assert phantom_id not in tts_cache
    assert migration.stats["tts_skipped_not_uuid"] == 1
    repaired = tts_cache[real_id]
    assert repaired.duration == pytest.approx(1.5)
    assert repaired.sample_rate == SAMPLE_RATE
    assert repaired.text == migrate.RECOVERED_TEXT
    assert repaired.file_key == f"tts/{real_id}.wav"
    assert get_storage().exists(repaired.file_key)
    assert migration.stats["tts_recovered_repaired"] == 1
