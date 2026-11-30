"""
Tests for bug C10: dubs used to cut off speech that did not fit its subtitle
slot, silently losing the ends of sentences.
"""

import shutil
import subprocess

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydub import AudioSegment

from app.models.transcription import TranscriptionSegment
from app.records import save_transcription, transcription_cache
from app.routers import transcription as transcription_router
from app.services import audio_fit, media_service, translation_service
from app.services.audio_fit import MAX_TEMPO, build_speech_track, fit_speech, time_stretch
from app.storage import get_storage, keys

RATE = 44100
HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg is not installed")


def tone_samples(ms: int, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(RATE * ms / 1000)) / RATE
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def tone(ms: int, freq: float = 440.0) -> AudioSegment:
    return audio_fit.samples_to_segment(tone_samples(ms, freq), RATE)


def seg(segment_id: int, start: float, end: float, text: str = "line") -> TranscriptionSegment:
    return TranscriptionSegment(id=segment_id, start=start, end=end, text=text)


@pytest.fixture()
def fake_stretch(monkeypatch):
    """Exact, FFmpeg-free time-stretch: keeps the first len/rate milliseconds."""

    def stretch(audio, rate):
        return audio[: int(len(audio) / rate)] if rate > 1 else audio

    monkeypatch.setattr(audio_fit, "time_stretch", stretch)


def dominant_frequency(audio: AudioSegment) -> float:
    samples = np.array(audio.get_array_of_samples(), dtype=np.float64)
    spectrum = np.abs(np.fft.rfft(samples))
    return float(np.fft.rfftfreq(len(samples), 1 / audio.frame_rate)[np.argmax(spectrum)])


# --- fit_speech ------------------------------------------------------------


def test_line_that_fits_its_slot_is_untouched(fake_stretch):
    fit = fit_speech(tone(800), slot_ms=1000, room_ms=1000)

    assert (len(fit.audio), fit.tempo, fit.cut_ms) == (800, 1.0, 0)


def test_line_uses_the_silence_before_the_next_line(fake_stretch):
    fit = fit_speech(tone(1500), slot_ms=1000, room_ms=2000)

    assert (len(fit.audio), fit.tempo, fit.cut_ms) == (1500, 1.0, 0)


def test_line_is_sped_up_when_the_gap_is_not_enough(fake_stretch):
    fit = fit_speech(tone(2500), slot_ms=1000, room_ms=2000)

    assert fit.tempo == pytest.approx(1.25)
    assert fit.cut_ms == 0
    assert len(fit.audio) == 2000


def test_speed_up_is_capped_and_the_rest_is_reported(fake_stretch):
    fit = fit_speech(tone(4000), slot_ms=1000, room_ms=2000)

    assert fit.tempo == MAX_TEMPO
    assert len(fit.audio) == 2000
    assert fit.cut_ms == int(4000 / MAX_TEMPO) - 2000


def test_room_is_never_smaller_than_the_slot(fake_stretch):
    """Overlapping subtitles: the next line starts before this one ends."""
    fit = fit_speech(tone(1000), slot_ms=1000, room_ms=400)

    assert (len(fit.audio), fit.cut_ms) == (1000, 0)


# --- build_speech_track ----------------------------------------------------


def _synth_by_text(lengths: dict[str, int]):
    return lambda text: (tone_samples(lengths[text]), RATE)


def test_regression_old_fitter_cut_this_line_in_half(fake_stretch):
    """2 s of speech in a 1 s slot with 2 s of silence after it.

    The old fitter sped it up 2x with pydub and then sliced it to 1 s. Now it
    plays in full at normal speed.
    """
    segments = [seg(0, 0.0, 1.0, "long"), seg(1, 3.0, 4.0, "next")]
    track, report, rate = build_speech_track(
        segments, _synth_by_text({"long": 2000, "next": 500}), 4000, can_extend=False
    )

    assert rate == RATE
    assert report.to_dict()["sped_up"] == 0 and report.cut == 0
    assert track[1500:1950].rms > 0  # the second half of the line is still there
    assert track[2100:2900].rms == 0  # and stops before the next line


def test_last_line_may_run_past_the_end_when_the_track_can_grow(fake_stretch):
    segments = [seg(0, 0.0, 1.0, "last")]
    track, report, _ = build_speech_track(
        segments, _synth_by_text({"last": 2500}), 1000, can_extend=True
    )

    assert len(track) >= 2500
    assert report.cut == 0 and report.sped_up == 0


def test_last_line_of_a_video_dub_must_end_with_the_video(fake_stretch):
    segments = [seg(0, 0.0, 1.0, "last")]
    track, report, _ = build_speech_track(
        segments, _synth_by_text({"last": 2500}), 1000, can_extend=False
    )

    assert report.sped_up == 1 and report.cut == 1
    detail = report.details[0]
    assert detail["segment_id"] == 0
    assert detail["room_ms"] == 1000
    assert detail["tempo"] == MAX_TEMPO
    assert detail["cut_ms"] == int(2500 / MAX_TEMPO) - 1000
    assert len(track) <= 1000 + audio_fit.TOLERANCE_MS


def test_empty_and_zero_length_lines_are_skipped(fake_stretch):
    segments = [seg(0, 0.0, 1.0, "  "), seg(1, 1.0, 1.0, "zero"), seg(2, 1.0, 2.0, "ok")]
    _track, report, _ = build_speech_track(
        segments, _synth_by_text({"ok": 500}), 2000, can_extend=False
    )

    assert report.lines == 1


def test_report_dict_shape(fake_stretch):
    segments = [seg(0, 0.0, 1.0, "a"), seg(1, 1.0, 2.0, "b")]
    _track, report, _ = build_speech_track(
        segments, _synth_by_text({"a": 1300, "b": 400}), 2000, can_extend=False
    )

    assert report.to_dict() == {
        "lines": 2,
        "sped_up": 1,
        "cut": 0,
        "max_tempo": MAX_TEMPO,
        "details": [
            {
                "segment_id": 0,
                "start": 0.0,
                "text": "a",
                "spoken_ms": 1300,
                "room_ms": 1000,
                "tempo": 1.3,
                "cut_ms": 0,
            }
        ],
    }


# --- time_stretch ----------------------------------------------------------


@needs_ffmpeg
def test_ffmpeg_stretch_shortens_without_changing_pitch():
    original = tone(2000, freq=440)

    stretched = time_stretch(original, 1.25)

    assert len(stretched) == pytest.approx(1600, abs=40)
    # A naive speed-up would raise the pitch to 550 Hz.
    assert dominant_frequency(stretched) == pytest.approx(440, abs=10)


def test_stretch_falls_back_to_pydub_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(audio_fit.shutil, "which", lambda name: None)

    stretched = time_stretch(tone(2000), 1.25)

    assert len(stretched) < 2000


def test_no_stretch_needed_returns_the_same_audio():
    audio = tone(500)

    assert time_stretch(audio, 1.0) is audio


# --- Through the services --------------------------------------------------


def test_translated_audio_records_its_fit_report(monkeypatch, fake_stretch):
    def fake_synthesize(text, model_name, voice, speed, pitch, language, instruction=None):
        return tone_samples(2500 if text == "Hola a todos" else 300), RATE, 0.0

    monkeypatch.setattr(translation_service, "synthesize_audio", fake_synthesize)
    project = {
        "id": "tx1",
        "translations": {
            "es": {
                "language": "es",
                "segments": [
                    {"id": 0, "start": 0.0, "end": 1.0, "text": "Hola a todos"},
                    {"id": 1, "start": 2.0, "end": 3.0, "text": "Adiós"},
                ],
            }
        },
    }

    translation = translation_service.generate_translation_tts_audio(
        transcription_id="tx1", transcription=project, target_language="es"
    )

    report = translation["tts_fit_report"]
    assert (report["sped_up"], report["cut"]) == (1, 0)
    assert report["details"][0]["text"] == "Hola a todos"


@pytest.fixture()
def tiny_video(tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:d=3:r=10",
            "-f", "lavfi", "-i", "sine=frequency=300:duration=3",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(path),
        ],
        check=True,
    )
    return path


@needs_ffmpeg
def test_dub_render_reports_fitting_in_record_and_headers(monkeypatch, tiny_video):
    def fake_synthesize(text, model_name, voice, speed, pitch, language, instruction=None):
        return tone_samples(1500 if text == "Hello there" else 400), RATE, 0.0

    monkeypatch.setattr(media_service, "synthesize_audio", fake_synthesize)
    get_storage().put_file(keys.source_key("tx1", "clip.mp4"), tiny_video)
    save_transcription(
        {
            "id": "tx1",
            "filename": "clip.mp4",
            "created_at": "2026-01-01T00:00:00",
            "is_video": True,
            "source_path": keys.source_key("tx1", "clip.mp4"),
            "result": {
                "text": "Hello there. Bye.",
                "language": "en",
                "segments": [
                    {"id": 0, "start": 0.0, "end": 1.0, "text": "Hello there"},
                    {"id": 1, "start": 1.2, "end": 2.0, "text": "Bye"},
                ],
            },
            "media_paths": {},
        }
    )
    app = FastAPI()
    app.include_router(transcription_router.router)

    response = TestClient(app).post("/api/v1/dub/tx1", data={"language": "original"})

    assert response.status_code == 200, response.text
    assert response.headers["x-dub-lines-sped-up"] == "1"
    assert response.headers["x-dub-lines-cut"] == "0"
    report = transcription_cache["tx1"]["dub_reports"]["original"]
    assert (report["lines"], report["sped_up"], report["cut"]) == (2, 1, 0)
    assert report["details"][0]["room_ms"] == 1200
