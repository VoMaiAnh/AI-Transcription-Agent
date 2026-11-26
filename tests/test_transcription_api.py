from fastapi import FastAPI
from fastapi.testclient import TestClient

import pytest

from app.routers import transcription as transcription_router
from app.storage import get_storage, keys


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(transcription_router.router)
    return TestClient(app)


def _cache_transcription(transcription_id: str = "tx1", is_video: bool = False):
    transcription_router.transcription_cache[transcription_id] = {
        "id": transcription_id,
        "filename": "sample.mp4" if is_video else "sample.wav",
        "result": {
            "text": "Hello world",
            "language": "en",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hello world"}],
            "model_type": "whisper",
        },
        "created_at": "2026-05-19T00:00:00",
        "is_video": is_video,
        "source_path": keys.source_key(
            transcription_id, "sample.mp4" if is_video else "sample.wav"
        ),
        "source_size": 1024,
        "subtitle_paths": {},
        "media_paths": {},
        "model_used": "whisper-base",
        "model_type": "whisper",
        "time_taken": 1.23,
    }


def _store_render(transcription_id: str, name: str, content: bytes) -> str:
    key = keys.render_key(transcription_id, name)
    get_storage().put_bytes(key, content)
    return key


def test_transcribe_contract_uses_mocked_service(client, monkeypatch):
    async def fake_process_transcription(file, language=None, model=None, task="transcribe"):
        return (
            "tx1",
            {
                "id": "tx1",
                "filename": "sample.wav",
                "result": {
                    "text": "Hello world",
                    "language": language,
                    "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hello world"}],
                    "model_type": "whisper",
                },
                "is_video": False,
                "model_used": model or "whisper-base",
                "model_type": "whisper",
                "time_taken": 0.5,
            },
            [],
        )

    monkeypatch.setattr(transcription_router, "process_transcription", fake_process_transcription)

    response = client.post(
        "/api/v1/transcribe",
        files={"file": ("sample.wav", b"audio", "audio/wav")},
        data={"language": "en", "model": "whisper-base"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "transcription_id": "tx1",
        "filename": "sample.wav",
        "language": "en",
        "text": "Hello world",
        "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hello world"}],
        "time_taken": 0.5,
        "model_used": "whisper-base",
        "model_type": "whisper",
        "is_video": False,
    }


def test_get_subtitle_uses_query_parameter_and_stores_file(client):
    _cache_transcription()

    response = client.get("/api/v1/subtitle/tx1?format=vtt")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/vtt")
    assert response.headers["content-disposition"] == 'attachment; filename="sample.vtt"'
    assert response.text.startswith("WEBVTT")
    stored_key = transcription_router.transcription_cache["tx1"]["subtitle_paths"]["vtt"]
    assert stored_key == "projects/tx1/subtitles/sample.vtt"
    assert get_storage().exists(stored_key)


def test_post_subtitle_remains_backward_compatible(client):
    _cache_transcription()

    response = client.post("/api/v1/subtitle/tx1", data={"format": "srt"})

    assert response.status_code == 200
    assert "00:00:00,000 --> 00:00:01,000" in response.text


def test_subtitle_rejects_unknown_format(client):
    _cache_transcription()

    response = client.get("/api/v1/subtitle/tx1?format=ass")

    assert response.status_code == 400
    assert "Unsupported subtitle format" in response.json()["detail"]


def test_list_and_get_read_from_database(client):
    _cache_transcription("older")
    _cache_transcription("newer")
    record = transcription_router.transcription_cache["newer"]
    record["created_at"] = "2026-06-01T00:00:00"
    transcription_router.save_transcription(record)

    listing = client.get("/api/v1/list").json()

    assert listing["total"] == 2
    assert [item["id"] for item in listing["transcriptions"]] == ["newer", "older"]
    assert client.get("/api/v1/transcription/older").json()["filename"] == "sample.wav"
    assert client.get("/api/v1/transcription/missing").status_code == 404


def test_source_streams_from_storage_with_byte_ranges(client):
    _cache_transcription()
    get_storage().put_bytes(keys.source_key("tx1", "sample.wav"), b"0123456789")

    full = client.get("/api/v1/transcription/tx1/source")
    partial = client.get("/api/v1/transcription/tx1/source", headers={"Range": "bytes=2-5"})

    assert full.status_code == 200
    assert full.content == b"0123456789"
    assert partial.status_code == 206
    assert partial.content == b"2345"


def test_missing_source_object_returns_410(client):
    _cache_transcription()

    response = client.get("/api/v1/transcription/tx1/source")

    assert response.status_code == 410


def test_delete_removes_record_and_all_project_files(client):
    _cache_transcription()
    storage = get_storage()
    storage.put_bytes(keys.source_key("tx1", "sample.wav"), b"audio")
    storage.put_bytes(keys.render_key("tx1", "dubbed_es.mp4"), b"video")
    storage.put_bytes(keys.render_key("other", "keep.mp4"), b"keep")

    response = client.delete("/api/v1/transcription/tx1")

    assert response.status_code == 200
    assert "tx1" not in transcription_router.transcription_cache
    assert not storage.exists(keys.source_key("tx1", "sample.wav"))
    assert not storage.exists(keys.render_key("tx1", "dubbed_es.mp4"))
    assert storage.exists(keys.render_key("other", "keep.mp4"))


def test_embed_subtitle_contract_uses_mocked_media_pipeline(client, monkeypatch):
    _cache_transcription(is_video=True)

    def fake_create_subtitled_video(transcription_id, transcription, mode="soft", format="srt"):
        assert transcription_id == "tx1"
        assert mode == "soft"
        assert format == "srt"
        key = _store_render("tx1", "subtitles_srt.mkv", b"video")
        transcription["media_paths"]["subtitles_soft_srt"] = key
        return key

    monkeypatch.setattr(transcription_router, "create_subtitled_video", fake_create_subtitled_video)

    response = client.post("/api/v1/subtitle/tx1/embed", data={"mode": "soft", "format": "srt"})

    assert response.status_code == 200
    assert response.content == b"video"
    assert response.headers["x-subtitle-mode"] == "soft"
    assert response.headers["content-type"] == "video/x-matroska"
    saved = transcription_router.transcription_cache["tx1"]
    assert saved["media_paths"]["subtitles_soft_srt"] == "projects/tx1/renders/subtitles_srt.mkv"


def test_dub_video_contract_uses_mocked_media_pipeline(client, monkeypatch):
    _cache_transcription(is_video=True)

    def fake_create_dubbed_video(transcription_id, transcription, **kwargs):
        assert transcription_id == "tx1"
        assert kwargs["voice"] == "default"
        assert kwargs["original_volume"] == 0.15
        return _store_render("tx1", "dubbed_original.mp4", b"dubbed")

    monkeypatch.setattr(transcription_router, "create_dubbed_video", fake_create_dubbed_video)

    response = client.post("/api/v1/dub/tx1", data={"voice": "default"})

    assert response.status_code == 200
    assert response.content == b"dubbed"


def test_combined_dub_subtitle_contract_uses_mocked_media_pipeline(client, monkeypatch):
    _cache_transcription(is_video=True)

    def fake_create_dubbed_subtitled_video(transcription_id, transcription, **kwargs):
        assert transcription_id == "tx1"
        assert kwargs["language"] == "es"
        assert kwargs["subtitle_mode"] == "hard"
        assert kwargs["subtitle_format"] == "srt"
        assert kwargs["voice"] == "M1"
        assert kwargs["original_volume"] == 0.0
        return _store_render("tx1", "dubbed_es_burned.mp4", b"combined")

    monkeypatch.setattr(
        transcription_router,
        "create_dubbed_subtitled_video",
        fake_create_dubbed_subtitled_video,
    )

    response = client.post(
        "/api/v1/dub/tx1/subtitle",
        data={
            "language": "es",
            "subtitle_mode": "hard",
            "subtitle_format": "srt",
            "voice": "M1",
            "original_volume": "0",
        },
    )

    assert response.status_code == 200
    assert response.content == b"combined"
    assert response.headers["x-track-language"] == "es"
    assert response.headers["x-subtitle-mode"] == "hard"
