"""
NVIDIA Parakeet TDT 0.6B v3 speech recognition (fix for bug C1, option B).

The model runs with ONNX Runtime through the ``onnx-asr`` package, so it needs
neither NeMo nor a GPU. Before this change the "Parakeet" option silently ran
Whisper small.

Pipeline:
1. Decode any audio or video file to 16 kHz mono with FFmpeg.
2. Silero voice activity detection splits the audio into speech segments
   (up to 20 s each); Parakeet transcribes each with a time per token.
3. Tokens are joined into words and words into subtitle-sized lines.
4. Parakeet does not report the language it heard, so when none was given,
   Whisper tiny detects it from the first 30 seconds. Translation needs it.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from app.config import settings
from app.models.transcription import TranscriptionResult, TranscriptionSegment

ONNX_ASR_MODEL = "nemo-parakeet-tdt-0.6b-v3"
MODEL_ALIASES = {
    "parakeet-tdt-0.6b",
    "parakeet-tdt-0.6b-v3",
    "nvidia/parakeet-tdt-0.6b-v3",
    ONNX_ASR_MODEL,
}
SAMPLE_RATE = 16_000

# The 25 European languages Parakeet TDT 0.6B v3 was trained on.
PARAKEET_LANGUAGES = {
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it",
    "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
}  # fmt: skip

# Subtitle line limits.
MAX_LINE_SECONDS = 6.0
MAX_LINE_CHARS = 84
# End a line at a sentence end once it is at least this long.
MIN_SENTENCE_LINE_SECONDS = 1.0
SENTENCE_ENDINGS = (".", "?", "!", "…", ";")

_runtime: dict[str, Any] = {}
_runtime_lock = threading.Lock()


class ParakeetUnavailableError(RuntimeError):
    """Raised when the onnx-asr backend is not installed."""


def resolve_model_name(model_name: Optional[str]) -> str:
    """Map the app's Parakeet model ids to the onnx-asr model name."""
    name = (model_name or settings.PARAKEET_MODEL).strip()
    if name not in MODEL_ALIASES:
        raise ValueError(
            f"Unknown Parakeet model '{name}'. Supported: parakeet-tdt-0.6b (v3)."
        )
    return ONNX_ASR_MODEL


def validate_language(language: Optional[str]) -> Optional[str]:
    """
    Return the base language code, or raise if Parakeet cannot transcribe it.

    Parakeet detects the spoken language itself; a code given here is only
    checked and recorded, it does not steer the model.
    """
    if not language or not language.strip():
        return None
    code = language.strip().lower().replace("_", "-").split("-")[0]
    if code not in PARAKEET_LANGUAGES:
        supported = ", ".join(sorted(PARAKEET_LANGUAGES))
        raise ValueError(
            f"Parakeet TDT 0.6B v3 does not support language '{language}'. "
            f"It supports: {supported}. Use a Whisper model for other languages."
        )
    return code


def load_parakeet_model(model_name: Optional[str] = None) -> Any:
    """
    Load Parakeet with Silero VAD and token timestamps, once per process.

    The first call downloads the model from Hugging Face (about 670 MB with
    the default int8 quantization, 2.5 GB without).
    """
    onnx_name = resolve_model_name(model_name)
    quantization = settings.PARAKEET_QUANTIZATION or None
    cache_key = f"{onnx_name}:{quantization}"

    with _runtime_lock:
        if cache_key in _runtime:
            return _runtime[cache_key]
        try:
            import onnx_asr
        except ImportError as exc:
            raise ParakeetUnavailableError(
                "The Parakeet backend is not installed. Install it with "
                "`pip install onnx-asr[cpu,hub]` and restart the API."
            ) from exc

        model = onnx_asr.load_model(onnx_name, quantization=quantization)
        vad = onnx_asr.load_vad("silero")
        _runtime[cache_key] = model.with_vad(vad).with_timestamps()
        return _runtime[cache_key]


def _load_waveform(audio_path: str) -> np.ndarray:
    """Decode any media file to 16 kHz mono float32 samples with FFmpeg."""
    import whisper

    return np.asarray(whisper.load_audio(audio_path, sr=SAMPLE_RATE), dtype=np.float32)


def detect_spoken_language(waveform: np.ndarray) -> Optional[str]:
    """Detect the spoken language with Whisper tiny (first 30 s). None on failure."""
    try:
        import whisper

        from app.services.transcription_service import load_whisper_model

        model = load_whisper_model("tiny")
        clip = whisper.pad_or_trim(waveform)
        mel = whisper.log_mel_spectrogram(clip, n_mels=model.dims.n_mels).to(
            model.device
        )
        _, probabilities = model.detect_language(mel)
        return str(max(probabilities, key=probabilities.get))
    except Exception:
        return None


@dataclass
class _Word:
    text: str
    start: float
    end: float


def _words_from_segment(segment: Any) -> list[_Word]:
    """Join a VAD segment's tokens into words with absolute times."""
    tokens: list[str] = list(getattr(segment, "tokens", None) or [])
    times: list[float] = list(getattr(segment, "timestamps", None) or [])
    if not tokens or len(tokens) != len(times):
        return []

    words: list[_Word] = []
    starts_new_word = True
    for token, offset in zip(tokens, times):
        if not token.strip():  # a lone word-boundary token
            starts_new_word = True
            continue
        at = float(segment.start) + float(offset)
        if starts_new_word or token[:1].isspace() or not words:
            words.append(_Word(token.strip(), at, at))
        else:
            words[-1].text += token
        starts_new_word = False

    # A word lasts until the next word starts; the last one until the segment ends.
    for word, following in zip(words, words[1:]):
        word.end = following.start
    if words:
        words[-1].end = max(words[-1].start, float(segment.end))
    return words


def _lines_from_words(words: list[_Word]) -> list[tuple[float, float, str]]:
    """Group words into subtitle lines."""
    lines: list[tuple[float, float, str]] = []
    current: list[_Word] = []

    def flush() -> None:
        if current:
            lines.append(
                (current[0].start, current[-1].end, " ".join(w.text for w in current))
            )
            current.clear()

    for word in words:
        if current:
            too_long = word.end - current[0].start > MAX_LINE_SECONDS
            too_wide = len(" ".join(w.text for w in [*current, word])) > MAX_LINE_CHARS
            if too_long or too_wide:
                flush()
        current.append(word)
        if (
            word.text.endswith(SENTENCE_ENDINGS)
            and current[-1].end - current[0].start >= MIN_SENTENCE_LINE_SECONDS
        ):
            flush()
    flush()
    return lines


def segments_to_lines(vad_segments: Iterable[Any]) -> list[TranscriptionSegment]:
    """Turn onnx-asr timestamped VAD segments into subtitle lines."""
    result: list[TranscriptionSegment] = []
    for segment in vad_segments:
        words = _words_from_segment(segment)
        if words:
            lines = _lines_from_words(words)
        else:  # no token times: keep the VAD segment as one line
            text = str(getattr(segment, "text", "") or "").strip()
            lines = [(float(segment.start), float(segment.end), text)] if text else []
        for start, end, text in lines:
            result.append(
                TranscriptionSegment(
                    id=len(result), start=round(start, 3), end=round(end, 3), text=text
                )
            )
    return result


def transcribe_with_parakeet(
    audio_path: str,
    language: Optional[str] = None,
    model_name: Optional[str] = None,
) -> TranscriptionResult:
    """
    Transcribe a media file with Parakeet TDT 0.6B v3.

    Args:
        audio_path: Any audio or video file FFmpeg can read.
        language: Optional language code. Checked against Parakeet's languages
            and recorded; detected with Whisper tiny when omitted.
        model_name: Parakeet model id (see MODEL_ALIASES).
    """
    language_code = validate_language(language)
    adapter = load_parakeet_model(model_name)
    waveform = _load_waveform(audio_path)

    segments = segments_to_lines(adapter.recognize(waveform, sample_rate=SAMPLE_RATE))
    text = " ".join(segment.text for segment in segments).strip()

    return TranscriptionResult(
        text=text,
        language=language_code or detect_spoken_language(waveform),
        segments=segments,
        model_type="parakeet",
    )
