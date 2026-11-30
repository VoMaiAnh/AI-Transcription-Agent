"""
Tests for bug C1 (option B): the "Parakeet" option used to run Whisper small.
It now runs NVIDIA Parakeet TDT 0.6B v3 through onnx-asr.

These tests use fake model output in the shape onnx-asr returns, so they need
no model download. The real model was checked separately (see the C1 entry in
docs/IMPROVEMENT_PLAN.md).
"""

from dataclasses import dataclass, field

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import transcription as transcription_router
from app.services import parakeet_service, transcription_service
from app.services.parakeet_service import (
    MAX_LINE_CHARS,
    MAX_LINE_SECONDS,
    segments_to_lines,
    validate_language,
)


@dataclass
class FakeVadSegment:
    """Same fields as onnx_asr's TimestampedSegmentResult."""

    start: float
    end: float
    text: str
    tokens: list[str] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)


def spoken(start: float, words: list[str], step: float = 0.4) -> FakeVadSegment:
    """A VAD segment where each word is one token, `step` seconds apart."""
    tokens = [f" {word}" for word in words]
    times = [round(i * step, 3) for i in range(len(words))]
    return FakeVadSegment(
        start=start,
        end=start + len(words) * step,
        text=" ".join(words),
        tokens=tokens,
        timestamps=times,
    )


class FakeAdapter:
    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def recognize(self, waveform, sample_rate=16000):
        self.calls.append((waveform.shape, sample_rate))
        return iter(self.segments)


@pytest.fixture()
def fake_model(monkeypatch):
    adapter = FakeAdapter(
        [
            spoken(0.5, ["Hola", "a", "todos.", "Hoy", "hablamos", "de", "RAG."]),
            spoken(5.0, ["Empezamos", "ya."]),
        ]
    )
    detected = {"calls": 0}

    def fake_detect(waveform):
        detected["calls"] += 1
        return "es"

    monkeypatch.setattr(parakeet_service, "load_parakeet_model", lambda name=None: adapter)
    monkeypatch.setattr(parakeet_service, "_load_waveform", lambda path: np.zeros(16000, np.float32))
    monkeypatch.setattr(parakeet_service, "detect_spoken_language", fake_detect)
    return adapter, detected


# --- Turning model output into subtitle lines -----------------------------------


def test_tokens_become_words_with_absolute_times():
    segment = FakeVadSegment(
        start=10.0,
        end=11.2,
        text="Buenos días",
        tokens=[" Bue", "nos", " dí", "as"],
        timestamps=[0.0, 0.2, 0.5, 0.8],
    )

    lines = segments_to_lines([segment])

    assert [(line.start, line.end, line.text) for line in lines] == [(10.0, 11.2, "Buenos días")]


def test_lines_break_at_sentence_ends():
    lines = segments_to_lines([spoken(0.0, ["Hola", "a", "todos.", "Hoy", "hablamos", "de", "RAG."])])

    assert [line.text for line in lines] == ["Hola a todos.", "Hoy hablamos de RAG."]
    assert lines[0].end == pytest.approx(lines[1].start)


def test_very_short_sentences_are_kept_together():
    lines = segments_to_lines([spoken(0.0, ["Sí.", "Claro.", "Vamos."], step=0.3)])

    assert [line.text for line in lines] == ["Sí. Claro. Vamos."]


def test_long_speech_without_punctuation_is_split_by_duration():
    lines = segments_to_lines([spoken(0.0, [f"palabra{i}" for i in range(40)], step=0.4)])

    assert len(lines) > 1
    assert all(line.end - line.start <= MAX_LINE_SECONDS for line in lines)


def test_lines_are_split_by_width():
    lines = segments_to_lines([spoken(0.0, ["supercalifragilistic"] * 12, step=0.1)])

    assert len(lines) > 1
    assert all(len(line.text) <= MAX_LINE_CHARS for line in lines)


def test_lone_boundary_tokens_start_a_new_word():
    segment = FakeVadSegment(
        start=0.0, end=1.0, text="a b", tokens=["a", " ", "b"], timestamps=[0.0, 0.3, 0.5]
    )

    assert segments_to_lines([segment])[0].text == "a b"


def test_segment_without_token_times_is_kept_whole():
    lines = segments_to_lines([FakeVadSegment(start=2.0, end=4.5, text=" Texto completo ")])

    assert [(line.start, line.end, line.text) for line in lines] == [(2.0, 4.5, "Texto completo")]


def test_line_ids_run_across_segments():
    lines = segments_to_lines([spoken(0.0, ["Uno.", "Dos."], 0.6), spoken(3.0, ["Tres."], 1.2)])

    assert [line.id for line in lines] == list(range(len(lines)))


# --- Languages and models -------------------------------------------------------


@pytest.mark.parametrize(("given", "expected"), [(None, None), ("", None), ("es", "es"), ("pt-BR", "pt"), ("EN", "en")])
def test_supported_languages(given, expected):
    assert validate_language(given) == expected


@pytest.mark.parametrize("language", ["ja", "zh", "ko", "ar", "hi", "vi"])
def test_unsupported_languages_are_rejected(language):
    with pytest.raises(ValueError, match="Use a Whisper model"):
        validate_language(language)


@pytest.mark.parametrize(
    "name", ["parakeet-tdt-0.6b", "parakeet-tdt-0.6b-v3", "nvidia/parakeet-tdt-0.6b-v3", None]
)
def test_model_aliases_resolve_to_the_onnx_model(name):
    assert parakeet_service.resolve_model_name(name) == "nemo-parakeet-tdt-0.6b-v3"


def test_unknown_parakeet_model_is_rejected():
    with pytest.raises(ValueError):
        parakeet_service.resolve_model_name("parakeet-ctc-1.1b")


# --- transcribe_with_parakeet -----------------------------------------------


def test_transcribe_uses_parakeet_not_whisper(fake_model, monkeypatch):
    adapter, detected = fake_model
    monkeypatch.setattr(
        transcription_service,
        "transcribe_with_whisper",
        lambda *a, **k: pytest.fail("Whisper must not transcribe for the Parakeet option"),
    )

    result = transcription_service.transcribe_with_parakeet("clip.mp3", model_name="parakeet-tdt-0.6b")

    assert result.model_type == "parakeet"
    assert result.language == "es"
    assert detected["calls"] == 1
    assert adapter.calls == [((16000,), 16000)]
    assert [s.text for s in result.segments] == ["Hola a todos.", "Hoy hablamos de RAG.", "Empezamos ya."]
    assert result.text == "Hola a todos. Hoy hablamos de RAG. Empezamos ya."


def test_given_language_skips_detection(fake_model):
    _adapter, detected = fake_model

    result = parakeet_service.transcribe_with_parakeet("clip.mp3", language="es")

    assert result.language == "es"
    assert detected["calls"] == 0


def test_missing_backend_raises_a_clear_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_onnx_asr(name, *args, **kwargs):
        if name == "onnx_asr":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    parakeet_service._runtime.clear()
    monkeypatch.setattr(builtins, "__import__", no_onnx_asr)

    with pytest.raises(parakeet_service.ParakeetUnavailableError, match="pip install onnx-asr"):
        parakeet_service.load_parakeet_model()


# --- Through the API ---------------------------------------------------------


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(transcription_router.router)
    return TestClient(app)


def test_api_transcribes_with_parakeet(client, fake_model):
    response = client.post(
        "/api/v1/transcribe",
        files={"file": ("clip.wav", b"RIFF-not-really-audio", "audio/wav")},
        data={"model": "parakeet-tdt-0.6b"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_type"] == "parakeet"
    assert body["language"] == "es"
    assert len(body["segments"]) == 3


def test_api_rejects_unsupported_language_before_processing(client, fake_model):
    adapter, _ = fake_model

    response = client.post(
        "/api/v1/transcribe",
        files={"file": ("clip.wav", b"RIFF", "audio/wav")},
        data={"model": "parakeet-tdt-0.6b", "language": "ja"},
    )

    assert response.status_code == 400
    assert "Use a Whisper model" in response.json()["detail"]
    assert adapter.calls == []


def test_api_reports_missing_backend_as_501(client, monkeypatch):
    def unavailable(name=None):
        raise parakeet_service.ParakeetUnavailableError("Install it with pip install onnx-asr")

    monkeypatch.setattr(parakeet_service, "load_parakeet_model", unavailable)

    response = client.post(
        "/api/v1/transcribe",
        files={"file": ("clip.wav", b"RIFF", "audio/wav")},
        data={"model": "parakeet-tdt-0.6b"},
    )

    assert response.status_code == 501
    assert "onnx-asr" in response.json()["detail"]
