"""
Fit synthesized speech into subtitle timing (fix for bug C10).

The old fitter sped speech up with pydub (choppy) and then sliced off whatever
still did not fit, silently, so dubs lost the ends of sentences. Now each line:

1. keeps its natural speed if it fits before the next line starts, using the
   silence after its own subtitle slot;
2. otherwise is time-stretched with FFmpeg ``atempo``, which keeps the pitch,
   up to ``MAX_TEMPO``;
3. and only if it is still too long is shortened, with a short fade-out, and
   reported, so the user can shorten that line's text.

``build_speech_track`` returns the mixed track plus a report of every line that
was sped up or shortened.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import scipy.io.wavfile as wavfile
from pydub import AudioSegment, effects

from app.models.transcription import TranscriptionSegment

# Faster than this and speech becomes hard to follow.
MAX_TEMPO = 1.5
# Overruns this small are inaudible and left alone.
TOLERANCE_MS = 20
FADE_OUT_MS = 60
# How far the last line may run past the last subtitle when the track can grow
# (translated audio). Video dubs are limited by the video length instead.
LAST_LINE_TAIL_MS = 2000

Synthesize = Callable[[str], tuple[np.ndarray, int]]


def samples_to_segment(audio_data: np.ndarray, sample_rate: int) -> AudioSegment:
    """Convert float samples in -1..1 into a pydub segment."""
    if audio_data.size == 0:
        return AudioSegment.silent(duration=0)
    pcm = (np.clip(audio_data, -1.0, 1.0) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, pcm)
    buffer.seek(0)
    return AudioSegment.from_file(buffer, format="wav")


def time_stretch(audio: AudioSegment, rate: float) -> AudioSegment:
    """
    Play ``audio`` ``rate`` times faster without changing its pitch.

    Uses FFmpeg's ``atempo`` filter. Falls back to pydub's chunk-based speedup
    when FFmpeg is not installed, which is choppier but keeps working.
    """
    if rate <= 1.0 or len(audio) == 0:
        return audio
    if shutil.which("ffmpeg") is None:
        return effects.speedup(audio, playback_speed=rate, chunk_size=50, crossfade=10)

    source = io.BytesIO()
    audio.export(source, format="wav")
    completed = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-filter:a",
            f"atempo={rate:.4f}",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=source.getvalue(),
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        message = completed.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(
            f"FFmpeg time-stretch failed: {message[-1] if message else 'no output'}"
        )
    return AudioSegment.from_file(io.BytesIO(completed.stdout), format="wav")


# Pitch factors this close to 1.0 are inaudible and skipped.
PITCH_EPSILON = 0.005


def shift_pitch(audio_data: np.ndarray, sample_rate: int, factor: float) -> np.ndarray:
    """
    Raise (``factor`` > 1) or lower (< 1) the pitch of mono float samples
    without changing their length. 2.0 is one octave up, 0.5 one octave down.

    FFmpeg replays the samples at ``factor`` times the rate (``asetrate``),
    which shifts the pitch and speeds them up, resamples back to the original
    rate, then restores the length with ``atempo``. Needs FFmpeg.
    """
    if abs(factor - 1.0) < PITCH_EPSILON or audio_data.size == 0:
        return audio_data
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("Changing the pitch needs FFmpeg, which is not installed")

    samples = np.ascontiguousarray(audio_data, dtype="<f4")
    filters = (
        f"asetrate={sample_rate * factor:.0f},"
        f"aresample={sample_rate},atempo={1 / factor:.4f}"
    )
    completed = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-filter:a",
            filters,
            "-f",
            "f32le",
            "-ac",
            "1",
            "pipe:1",
        ],
        input=samples.tobytes(),
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        message = completed.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(
            f"FFmpeg pitch shift failed: {message[-1] if message else 'no output'}"
        )
    return np.frombuffer(completed.stdout, dtype="<f4").astype(np.float32)


@dataclass
class FitResult:
    """Outcome of fitting one line."""

    audio: AudioSegment
    tempo: float = 1.0
    cut_ms: int = 0


def fit_speech(audio: AudioSegment, slot_ms: int, room_ms: int) -> FitResult:
    """
    Fit one line of speech.

    Args:
        audio: The synthesized line.
        slot_ms: Length of the line's subtitle.
        room_ms: Time until the next line starts (never less than slot_ms).
    """
    room_ms = max(room_ms, slot_ms)
    if len(audio) <= room_ms + TOLERANCE_MS:
        return FitResult(audio)

    tempo = min(len(audio) / room_ms, MAX_TEMPO)
    stretched = time_stretch(audio, tempo)
    if len(stretched) <= room_ms + TOLERANCE_MS:
        return FitResult(stretched, tempo=round(tempo, 3))

    cut_ms = len(stretched) - room_ms
    shortened = stretched[:room_ms].fade_out(min(FADE_OUT_MS, room_ms))
    return FitResult(shortened, tempo=round(tempo, 3), cut_ms=cut_ms)


@dataclass
class FitReport:
    """Which lines needed help to fit, for the UI and the API."""

    lines: int = 0
    sped_up: int = 0
    cut: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        segment: TranscriptionSegment,
        spoken_ms: int,
        room_ms: int,
        fit: FitResult,
    ) -> None:
        self.lines += 1
        if fit.tempo <= 1.0 and fit.cut_ms == 0:
            return
        if fit.tempo > 1.0:
            self.sped_up += 1
        if fit.cut_ms > 0:
            self.cut += 1
        self.details.append(
            {
                "segment_id": segment.id,
                "start": round(segment.start, 3),
                "text": segment.text.strip()[:120],
                "spoken_ms": spoken_ms,
                "room_ms": room_ms,
                "tempo": fit.tempo,
                "cut_ms": fit.cut_ms,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lines": self.lines,
            "sped_up": self.sped_up,
            "cut": self.cut,
            "max_tempo": MAX_TEMPO,
            "details": self.details,
        }


def build_speech_track(
    segments: Sequence[TranscriptionSegment],
    synthesize: Synthesize,
    base_duration_ms: int,
    can_extend: bool,
) -> tuple[AudioSegment, FitReport, Optional[int]]:
    """
    Synthesize every line and place it at its start time.

    Args:
        segments: Timed lines.
        synthesize: Returns (samples, sample_rate) for a line of text.
        base_duration_ms: Length of the track to build on.
        can_extend: Whether the last line may run past ``base_duration_ms``
            (by up to ``LAST_LINE_TAIL_MS``). True for standalone translated
            audio, False for a video dub that must end with the video.

    Returns:
        (track, report, sample rate of the synthesized speech or None)
    """
    ordered = sorted(segments, key=lambda segment: segment.start)
    track = AudioSegment.silent(duration=max(0, base_duration_ms))
    report = FitReport()
    sample_rate: Optional[int] = None

    for index, segment in enumerate(ordered):
        text = segment.text.strip()
        start_ms = int(segment.start * 1000)
        slot_ms = int((segment.end - segment.start) * 1000)
        if not text or slot_ms <= 0:
            continue

        next_start_ms = next(
            (
                int(other.start * 1000)
                for other in ordered[index + 1 :]
                if other.start > segment.start
            ),
            None,
        )
        if next_start_ms is None:
            end_ms = base_duration_ms + (LAST_LINE_TAIL_MS if can_extend else 0)
            next_start_ms = max(end_ms, start_ms + slot_ms)
        room_ms = max(slot_ms, next_start_ms - start_ms)

        samples, sample_rate = synthesize(text)
        spoken = samples_to_segment(samples, sample_rate)
        fit = fit_speech(spoken, slot_ms, room_ms)
        report.add(segment, len(spoken), room_ms, fit)

        # pydub's overlay silently drops audio past the end of the base track.
        overflow = start_ms + len(fit.audio) - len(track)
        if overflow > 0:
            track += AudioSegment.silent(duration=overflow)
        track = track.overlay(fit.audio, position=start_ms)

    return track, report, sample_rate
