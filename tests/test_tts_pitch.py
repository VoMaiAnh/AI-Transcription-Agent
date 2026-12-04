"""
Pitch used to be validated and then ignored. It is now applied with FFmpeg
after synthesis, for standalone TTS and for dubbing alike. The unused
``instruction`` option was removed.
"""

import shutil
import subprocess

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.records import tts_cache
from app.routers import tts as tts_router
from app.services import audio_fit, tts_service

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg is not installed")

SAMPLE_RATE = 44100


def _tone(frequency: float = 440.0, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


@pytest.fixture()
def fake_supertonic(monkeypatch):
    """Replace model loading and inference with a 1 s tone."""
    monkeypatch.setattr(tts_service, "load_tts_model", lambda name: {"model": object()})
    monkeypatch.setattr(
        tts_service,
        "_synthesize_with_supertonic",
        lambda model, text, voice, language, speed: (_tone(), SAMPLE_RATE, 1.0),
    )


def test_pitch_is_applied_after_synthesis(fake_supertonic, monkeypatch):
    calls = []

    def fake_shift(audio, sample_rate, factor):
        calls.append((sample_rate, factor))
        return audio[: len(audio) // 2]

    monkeypatch.setattr(tts_service.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(tts_service, "shift_pitch", fake_shift)

    audio, sample_rate, duration = tts_service.synthesize_audio(
        "Hello", "Supertone/supertonic-3", pitch=1.25, language="en"
    )

    assert calls == [(SAMPLE_RATE, 1.25)]
    assert sample_rate == SAMPLE_RATE
    assert duration == pytest.approx(len(audio) / SAMPLE_RATE)


def test_pitch_one_skips_ffmpeg_entirely(fake_supertonic, monkeypatch):
    monkeypatch.setattr(tts_service.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        tts_service, "shift_pitch", lambda *args: pytest.fail("shift_pitch called")
    )

    audio, _rate, _duration = tts_service.synthesize_audio(
        "Hello", "Supertone/supertonic-3", pitch=1.0, language="en"
    )

    assert len(audio) == SAMPLE_RATE


def test_pitch_without_ffmpeg_is_a_clear_501(fake_supertonic, monkeypatch):
    monkeypatch.setattr(tts_service.shutil, "which", lambda name: None)

    with pytest.raises(HTTPException) as caught:
        tts_service.synthesize_audio(
            "Hello", "Supertone/supertonic-3", pitch=1.5, language="en"
        )

    assert caught.value.status_code == 501
    assert "FFmpeg" in caught.value.detail


def test_shift_pitch_builds_the_ffmpeg_filter_chain(monkeypatch):
    captured = {}

    def fake_run(args, input, capture_output, check):
        captured["args"] = args
        return subprocess.CompletedProcess(args, 0, stdout=input, stderr=b"")

    monkeypatch.setattr(audio_fit.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(audio_fit.subprocess, "run", fake_run)

    tone = _tone()
    shifted = audio_fit.shift_pitch(tone, SAMPLE_RATE, 1.2)

    filters = captured["args"][captured["args"].index("-filter:a") + 1]
    assert filters == "asetrate=52920,aresample=44100,atempo=0.8333"
    assert shifted.dtype == np.float32
    np.testing.assert_allclose(shifted, tone)


def test_shift_pitch_leaves_unit_factor_alone(monkeypatch):
    monkeypatch.setattr(
        audio_fit.subprocess, "run", lambda *a, **k: pytest.fail("FFmpeg called")
    )
    tone = _tone()

    assert audio_fit.shift_pitch(tone, SAMPLE_RATE, 1.0) is tone


@needs_ffmpeg
def test_real_pitch_shift_changes_frequency_not_length():
    shifted = audio_fit.shift_pitch(_tone(440.0), SAMPLE_RATE, 1.5)

    spectrum = np.abs(np.fft.rfft(shifted))
    peak_hz = np.fft.rfftfreq(len(shifted), 1 / SAMPLE_RATE)[np.argmax(spectrum)]
    assert peak_hz == pytest.approx(660.0, abs=10.0)
    assert len(shifted) == pytest.approx(SAMPLE_RATE, rel=0.03)


def test_api_passes_pitch_and_no_longer_stores_instruction(monkeypatch):
    received = {}

    def fake_synthesize(text, model_name, voice, speed, pitch, language):
        received["pitch"] = pitch
        return _tone(seconds=0.5), SAMPLE_RATE, 0.5

    monkeypatch.setattr(tts_service, "synthesize_audio", fake_synthesize)
    app = FastAPI()
    app.include_router(tts_router.router)
    client = TestClient(app)

    response = client.post(
        "/api/v1/tts/synthesize",
        data={"text": "Hello", "pitch": "0.8", "instruction": "whisper softly"},
    )

    assert response.status_code == 200, response.text
    assert received["pitch"] == 0.8
    entry = tts_cache[response.headers["x-tts-id"]]
    assert entry.pitch == 0.8
    assert "instruction" not in entry.model_dump()
