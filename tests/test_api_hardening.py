"""
API hardening: a valid CORS default, error responses that do not leak server
details, half precision on CUDA, and torch imported only when needed.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.main import create_app
from app.routers import transcription as transcription_router
from app.services import transcription_service, translation_service
from app.services.media_service import FFmpegNotFoundError
from app.storage import ObjectNotFoundError

SECRET_PATH = r"C:\Users\someone\work\render-1234\out.mp4"


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(transcription_router.router)
    return TestClient(app)


def _cache_video(transcription_id: str = "tx1") -> None:
    transcription_router.transcription_cache[transcription_id] = {
        "id": transcription_id,
        "filename": "sample.mp4",
        "result": {"text": "Hello", "language": "en", "segments": []},
        "is_video": True,
        "source_path": f"projects/{transcription_id}/source/sample.mp4",
        "subtitle_paths": {},
        "media_paths": {},
        "translations": {},
    }


# CORS


def test_cors_default_is_not_a_wildcard_with_credentials():
    assert "*" not in settings.CORS_ORIGINS
    assert settings.CORS_ALLOW_CREDENTIALS is False


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [("http://localhost:3000", True), ("https://evil.example", False)],
)
def test_cors_preflight_only_allows_listed_origins(tmp_path, origin, allowed):
    client = TestClient(create_app(frontend_dist=tmp_path))

    response = client.options(
        "/api/v1/list",
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )

    assert (response.headers.get("access-control-allow-origin") == origin) is allowed


# Render errors


@pytest.mark.parametrize(
    ("error", "status", "must_contain", "must_not_contain"),
    [
        (RuntimeError(f"FFmpeg failed: cannot open {SECRET_PATH}"), 500, "server log", "someone"),
        (ObjectNotFoundError("projects/tx1/source/sample.mp4"), 410, "no longer in storage", "projects/"),
        (FFmpegNotFoundError("FFmpeg is not installed or is not on PATH."), 501, "FFmpeg", None),
        (ValueError("No timed segments available for dubbing"), 400, "No timed segments", None),
    ],
)
def test_dub_errors_are_sanitized(client, monkeypatch, error, status, must_contain, must_not_contain):
    _cache_video()

    def failing_render(**kwargs):
        raise error

    monkeypatch.setattr(transcription_router, "create_dubbed_video", failing_render)

    response = client.post("/api/v1/dub/tx1", data={"language": "original"})

    assert response.status_code == status
    detail = response.json()["detail"]
    assert must_contain in detail
    if must_not_contain:
        assert must_not_contain not in detail


def test_embed_errors_are_sanitized(client, monkeypatch):
    _cache_video()

    def failing_render(**kwargs):
        raise RuntimeError(f"FFmpeg failed: {SECRET_PATH}")

    monkeypatch.setattr(transcription_router, "create_subtitled_video", failing_render)

    response = client.post("/api/v1/subtitle/tx1/embed", data={"mode": "hard"})

    assert response.status_code == 500
    assert "someone" not in response.json()["detail"]


# Transcription errors


def _transcribe(client):
    return client.post(
        "/api/v1/transcribe",
        files={"file": ("clip.wav", b"RIFF-not-really-audio", "audio/wav")},
        data={"model": "whisper-base"},
    )


def test_unexpected_transcription_error_hides_details(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(f"CUDA out of memory while reading {SECRET_PATH}")

    monkeypatch.setattr(transcription_service, "transcribe_with_whisper", boom)

    response = _transcribe(client)

    assert response.status_code == 500
    assert "someone" not in response.json()["detail"]
    assert "server log" in response.json()["detail"]


def test_unreadable_media_is_a_400(client, monkeypatch):
    def undecodable(*args, **kwargs):
        raise RuntimeError("Failed to load audio: Invalid data found when processing input")

    monkeypatch.setattr(transcription_service, "transcribe_with_whisper", undecodable)

    response = _transcribe(client)

    assert response.status_code == 400
    assert "Could not read audio" in response.json()["detail"]


def test_missing_ffmpeg_is_reported_when_decoding(client, monkeypatch):
    def no_ffmpeg(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

    monkeypatch.setattr(transcription_service, "transcribe_with_whisper", no_ffmpeg)
    monkeypatch.setattr(transcription_service.shutil, "which", lambda name: None)

    response = _transcribe(client)

    assert response.status_code == 500
    assert "FFmpeg is not installed" in response.json()["detail"]


# Whisper device and precision


@pytest.fixture()
def fake_whisper(monkeypatch):
    calls = {}

    def transcribe(model, audio, language, task, fp16):
        calls["fp16"] = fp16
        calls["audio"] = audio
        return {"text": "Hi", "language": "en", "segments": []}

    fake = types.SimpleNamespace(
        load_model=lambda size, device: f"model-{size}-{device}",
        load_audio=lambda path: f"decoded:{Path(path).name}",
        transcribe=transcribe,
    )
    monkeypatch.setitem(sys.modules, "whisper", fake)
    monkeypatch.setattr(transcription_service, "MODEL_CACHE", {})
    return calls


@pytest.mark.parametrize(("device", "fp16"), [("cuda", True), ("cpu", False)])
def test_half_precision_only_on_cuda(fake_whisper, monkeypatch, device, fp16):
    monkeypatch.setattr(transcription_service, "get_device", lambda: device)

    transcription_service.transcribe_with_whisper("clip.mp4", model_size="whisper-base")

    assert fake_whisper["fp16"] is fp16
    # Video goes straight to Whisper's FFmpeg decoder; there is no moviepy step.
    assert fake_whisper["audio"] == "decoded:clip.mp4"
    assert transcription_service.MODEL_CACHE == {"whisper-base": f"model-base-{device}"}


def test_get_device_asks_torch_on_first_use(monkeypatch):
    gpu_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", gpu_torch)
    transcription_service.get_device.cache_clear()
    try:
        assert transcription_service.get_device() == "cuda"
    finally:
        transcription_service.get_device.cache_clear()


def test_importing_the_app_does_not_import_torch_or_whisper():
    code = (
        "import sys, app.main; "
        "print('torch' in sys.modules, 'whisper' in sys.modules)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parent.parent,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "False False"


# Chinese: subtitle-only translation


def test_chinese_transcripts_can_be_translated():
    assert translation_service.normalize_translation_language_code("zh") == "zh"
    assert translation_service.normalize_translation_language_code("Chinese") == "zh"
    assert translation_service.get_language_config("zh")["tts_supported"] is False


def test_chinese_translated_audio_is_refused():
    transcription = {"translations": {"zh": {"language": "zh", "segments": []}}}

    with pytest.raises(ValueError, match="subtitles only"):
        translation_service.generate_translation_tts_audio(
            transcription_id="tx1", transcription=transcription, target_language="zh"
        )
