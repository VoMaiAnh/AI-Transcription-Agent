"""
Tests for bug C5: TTS language auto-detection used to be skipped because an
empty language was turned into English before detection could run.
"""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.records import tts_cache
from app.routers import tts as tts_router
from app.services import tts_service
from app.services.tts_service import detect_language, resolve_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("안녕하세요, 만나서 반갑습니다", "ko"),
        ("今日はいい天気ですね", "ja"),  # kana mixed with Chinese characters
        ("你好，很高兴认识你", "na"),  # Chinese is not supported by Supertonic
        ("مرحبا بك في الاستوديو", "ar"),
        ("नमस्ते, आप कैसे हैं", "hi"),
        ("Καλημέρα σε όλους", "el"),
        ("Привет, как дела?", "ru"),
        ("Привіт, як справи? Ґанок і їжак", "uk"),
        ("Xin chào, bạn có khỏe không?", "vi"),
        ("Hello, how are you today?", "en"),
        ("Hola, ¿cómo estás?", "en"),  # Latin scripts other than Vietnamese fall back
        ("We visited 서울 last summer and loved the food there", "en"),  # dominant script wins
        ("12345 !?", "en"),  # no letters at all
        ("", "en"),
    ],
)
def test_detect_language_by_dominant_script(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize("requested", [None, "", "  ", "auto", "AUTO", " Auto ", "auto-detect"])
def test_empty_or_auto_detects_from_text(requested):
    assert resolve_language(requested, "안녕하세요") == "ko"


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("es", "es"), ("Spanish", "es"), ("EN", "en"), ("unknown", "na"), ("xx", "na")],
)
def test_explicit_language_wins_over_detection(requested, expected):
    assert resolve_language(requested, "안녕하세요") == expected


# --- Through the API -------------------------------------------------------


@pytest.fixture()
def captured_language(monkeypatch):
    captured: dict[str, str] = {}

    def fake_synthesize(text, model_name, voice, speed, pitch, language, instruction=None):
        captured["language"] = language
        tone = 0.2 * np.sin(np.linspace(0, 2 * np.pi * 220, 22050))
        return tone.astype(np.float32), 44100, 0.5

    monkeypatch.setattr(tts_service, "synthesize_audio", fake_synthesize)
    return captured


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(tts_router.router)
    return TestClient(app)


@pytest.mark.parametrize("language_field", [None, "", "Auto"])
def test_synthesize_without_language_detects_korean(client, captured_language, language_field):
    data = {"text": "안녕하세요, 만나서 반갑습니다"}
    if language_field is not None:
        data["language"] = language_field

    response = client.post("/api/v1/tts/synthesize", data=data)

    assert response.status_code == 200, response.text
    assert captured_language["language"] == "ko"
    assert tts_cache[response.headers["x-tts-id"]].language == "ko"


def test_synthesize_with_explicit_language_is_not_overridden(client, captured_language):
    response = client.post(
        "/api/v1/tts/synthesize",
        data={"text": "안녕하세요", "language": "en"},
    )

    assert response.status_code == 200
    assert captured_language["language"] == "en"


def test_synthesize_audio_detects_when_called_directly(monkeypatch):
    """Dub and translation code call synthesize_audio with language=None."""
    captured: dict[str, str] = {}

    def fake_engine(model, text, voice, language, speed):
        captured["language"] = language
        return np.full(4410, 0.1, dtype=np.float32), 44100, 0.1

    monkeypatch.setattr(tts_service, "load_tts_model", lambda name: {"model": None})
    monkeypatch.setattr(tts_service, "_synthesize_with_supertonic", fake_engine)

    tts_service.synthesize_audio("こんにちは", model_name=tts_service.DEFAULT_TTS_MODEL)
    assert captured["language"] == "ja"

    tts_service.synthesize_audio("Привет", tts_service.DEFAULT_TTS_MODEL, language="auto")
    assert captured["language"] == "ru"
