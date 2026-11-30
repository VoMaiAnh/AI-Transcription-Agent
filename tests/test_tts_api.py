"""
TTS API tests, including bug C4: saved TTS audio can be played back and the
internal storage key is not exposed.
"""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models.tts import TTSCacheEntry
from app.records import tts_cache
from app.routers import tts as tts_router
from app.services import tts_service
from app.storage import get_storage

TTS_ID = "5db932f5-6787-42ec-9862-923c2c83e58f"
AUDIO = b"RIFF" + bytes(range(256)) * 4


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(tts_router.router)
    return TestClient(app)


def _store_entry(tts_id: str = TTS_ID, file_key: "str | None" = None, **overrides):
    fields = {
        "id": tts_id,
        "text": "Hello there",
        "model": "Supertone/supertonic-3",
        "voice": "M1",
        "speed": 1.0,
        "pitch": 1.0,
        "language": "en",
        "duration": 1.0,
        "sample_rate": 44100,
        "created_at": "2026-01-01T00:00:00",
        "file_key": file_key,
        **overrides,
    }
    tts_cache[tts_id] = TTSCacheEntry(**fields)


def test_list_and_get_hide_the_storage_key(client):
    get_storage().put_bytes(f"tts/{TTS_ID}.wav", AUDIO)
    _store_entry(file_key=f"tts/{TTS_ID}.wav")
    _store_entry("11111111-1111-4111-8111-111111111111", created_at="2025-01-01T00:00:00")

    listing = client.get("/api/v1/tts/list").json()
    single = client.get(f"/api/v1/tts/result/{TTS_ID}").json()

    assert [item["has_audio"] for item in listing["results"]] == [True, False]
    assert all("file_key" not in item for item in listing["results"])
    assert single["has_audio"] is True
    assert "file_key" not in single


def test_audio_route_streams_full_and_ranged(client):
    get_storage().put_bytes(f"tts/{TTS_ID}.wav", AUDIO)
    _store_entry(file_key=f"tts/{TTS_ID}.wav")

    full = client.get(f"/api/v1/tts/result/{TTS_ID}/audio")
    partial = client.get(f"/api/v1/tts/result/{TTS_ID}/audio", headers={"Range": "bytes=0-3"})

    assert full.status_code == 200
    assert full.content == AUDIO
    assert full.headers["content-type"] == "audio/wav"
    assert partial.status_code == 206
    assert partial.content == b"RIFF"


def test_mp3_results_are_served_as_mpeg(client):
    get_storage().put_bytes(f"tts/{TTS_ID}.mp3", b"ID3-fake-mp3")
    _store_entry(file_key=f"tts/{TTS_ID}.mp3", output_format="mp3")

    response = client.get(f"/api/v1/tts/result/{TTS_ID}/audio")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"


def test_audio_route_errors(client):
    _store_entry("22222222-2222-4222-8222-222222222222")  # no file_key
    _store_entry(file_key=f"tts/{TTS_ID}.wav")  # key but object missing

    assert client.get("/api/v1/tts/result/unknown/audio").status_code == 404
    assert (
        client.get("/api/v1/tts/result/22222222-2222-4222-8222-222222222222/audio").status_code
        == 404
    )
    assert client.get(f"/api/v1/tts/result/{TTS_ID}/audio").status_code == 410


def test_deleted_result_audio_is_gone(client):
    get_storage().put_bytes(f"tts/{TTS_ID}.wav", AUDIO)
    _store_entry(file_key=f"tts/{TTS_ID}.wav")

    assert client.delete(f"/api/v1/tts/result/{TTS_ID}").status_code == 200

    assert client.get(f"/api/v1/tts/result/{TTS_ID}/audio").status_code == 404
    assert not get_storage().exists(f"tts/{TTS_ID}.wav")


def test_synthesized_audio_can_be_played_back_later(client, monkeypatch):
    def fake_synthesize(text, model_name, voice, speed, pitch, language, instruction=None):
        tone = 0.2 * np.sin(np.linspace(0, 2 * np.pi * 220, 22050))
        return tone.astype(np.float32), 44100, 0.5

    monkeypatch.setattr(tts_service, "synthesize_audio", fake_synthesize)

    created = client.post("/api/v1/tts/synthesize", data={"text": "Hello", "voice": "M1"})
    tts_id = created.headers["x-tts-id"]
    replay = client.get(f"/api/v1/tts/result/{tts_id}/audio")

    assert created.status_code == 200
    assert replay.status_code == 200
    assert replay.content == created.content
    assert client.get(f"/api/v1/tts/result/{tts_id}").json()["has_audio"] is True
