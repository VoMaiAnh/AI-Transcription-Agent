"""
TTS (Text-to-Speech) service for text to audio synthesis.
"""

import logging
import os
import shutil
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, TypedDict, cast

import numpy as np
import scipy.io.wavfile as wavfile
from fastapi.concurrency import run_in_threadpool

from app.concurrency import heavy_job
from app.models.tts import (
    TTSCacheEntry,
    TTSModelInfo,
    TTSVoiceInfo,
)
from app.records import tts_cache
from app.services.audio_fit import PITCH_EPSILON, shift_pitch
from app.storage import get_storage, keys
from app.storage.workspace import workspace

logger = logging.getLogger("syncra")

DEFAULT_TTS_MODEL = "Supertone/supertonic-3"
DEFAULT_TTS_VOICE = "M1"
DEFAULT_TTS_LANGUAGE = "en"
SUPERTONIC_SAMPLE_RATE = 44100
SUPERTONIC_TOTAL_STEPS = 8


class TTSModelConfig(TypedDict):
    """Static metadata for a supported TTS model."""

    name: str
    description: str
    sample_rate: int
    languages: list[str]
    model_family: str
    supports_instructions: bool
    supports_voice_presets: bool
    requires_reference_audio: bool
    features: list[str]


class TTSVoiceConfig(TypedDict):
    """Static metadata for a supported TTS voice."""

    name: str
    language: str
    model_family: str
    description: str
    native_language: str


class TTSModelRuntime(TypedDict):
    """Loaded TTS backend and its metadata."""

    model: Any
    config: TTSModelConfig
    family: str
    loaded: bool


SUPERTONIC_LANGUAGES = [
    "en",
    "ko",
    "ja",
    "ar",
    "bg",
    "cs",
    "da",
    "de",
    "el",
    "es",
    "et",
    "fi",
    "fr",
    "hi",
    "hr",
    "hu",
    "id",
    "it",
    "lt",
    "lv",
    "nl",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sv",
    "tr",
    "uk",
    "vi",
    "na",
]

LANGUAGE_ALIASES = {
    "unknown": "na",
    "fallback": "na",
    "eng": "en",
    "english": "en",
    "kor": "ko",
    "korean": "ko",
    "jpn": "ja",
    "japanese": "ja",
    "ara": "ar",
    "arabic": "ar",
    "bulgarian": "bg",
    "czech": "cs",
    "danish": "da",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "greek": "el",
    "spa": "es",
    "spanish": "es",
    "estonian": "et",
    "finnish": "fi",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "hin": "hi",
    "hindi": "hi",
    "croatian": "hr",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "lithuanian": "lt",
    "latvian": "lv",
    "dutch": "nl",
    "polish": "pl",
    "por": "pt",
    "portuguese": "pt",
    "romanian": "ro",
    "rus": "ru",
    "russian": "ru",
    "slovak": "sk",
    "slovenian": "sl",
    "swedish": "sv",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}

SUPERTONIC_VOICES = ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]

TTS_MODELS: dict[str, TTSModelConfig] = {
    DEFAULT_TTS_MODEL: {
        "name": "Supertonic 3",
        "description": "Lightning-fast on-device multilingual TTS using ONNX Runtime.",
        "sample_rate": SUPERTONIC_SAMPLE_RATE,
        "languages": SUPERTONIC_LANGUAGES,
        "model_family": "supertonic",
        "supports_instructions": False,
        "supports_voice_presets": True,
        "requires_reference_audio": False,
        "features": [
            "31 language codes plus unknown-language fallback",
            "Built-in voice styles M1-M5 and F1-F5",
            "ONNX Runtime local inference with no cloud call",
            "Expression tags such as <laugh>, <breath>, and <sigh>",
        ],
    },
}

VOICE_OPTIONS: dict[str, TTSVoiceConfig] = {
    voice_id: {
        "name": f"Supertonic {voice_id}",
        "language": "multilingual",
        "model_family": "supertonic",
        "description": "Built-in Supertonic 3 voice style",
        "native_language": "Multilingual",
    }
    for voice_id in SUPERTONIC_VOICES
}

TTS_MODEL_CACHE: dict[str, TTSModelRuntime] = {}


class TTSBackendUnavailableError(RuntimeError):
    """Raised when a configured TTS backend is not installed or configured."""


def normalize_language_code(language: Optional[str]) -> str:
    """Normalize user-facing language input into a Supertonic language code."""
    normalized = (language or "").strip().lower()
    if not normalized:
        return DEFAULT_TTS_LANGUAGE
    normalized = LANGUAGE_ALIASES.get(normalized, normalized)
    return normalized if normalized in SUPERTONIC_LANGUAGES else "na"


# Unicode blocks used to find a text's dominant writing system.
_SCRIPT_RANGES: list[tuple[str, list[tuple[int, int]]]] = [
    ("ko", [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)]),  # Hangul
    ("ja", [(0x3040, 0x30FF)]),  # Hiragana and Katakana
    ("han", [(0x4E00, 0x9FFF)]),  # Chinese characters (also used in Japanese)
    ("ar", [(0x0600, 0x06FF), (0x0750, 0x077F)]),  # Arabic
    ("hi", [(0x0900, 0x097F)]),  # Devanagari
    ("el", [(0x0370, 0x03FF)]),  # Greek
    ("cyrillic", [(0x0400, 0x04FF)]),
    ("latin", [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF)]),
]
_UKRAINIAN_LETTERS = set("\u0456\u0457\u0454\u0491\u0406\u0407\u0404\u0490")
# Letters used only by Vietnamese among Supertonic's Latin-script languages.
_VIETNAMESE_LETTERS = set("\u01a1\u01b0\u01a0\u01af") | {
    chr(cp) for cp in range(0x1EA0, 0x1EFA)
}

# Language inputs that ask for detection instead of naming a language.
AUTO_DETECT_VALUES = {"", "auto", "auto-detect", "autodetect", "detect"}


def _script_of(char: str) -> Optional[str]:
    code_point = ord(char)
    for script, ranges in _SCRIPT_RANGES:
        if any(low <= code_point <= high for low, high in ranges):
            return script
    return None


def detect_language(text: str) -> str:
    """
    Best-effort language detection for choosing a Supertonic language code.

    Picks the writing system most of the letters belong to, so one foreign
    word does not flip the whole text. It cannot tell Latin-script languages
    such as Spanish or German apart, so those fall back to English unless the
    text contains letters used only by Vietnamese. Chinese is not supported by
    Supertonic and maps to the "na" fallback.
    """
    counts: Counter[str] = Counter()
    for char in text:
        script = _script_of(char)
        if script:
            counts[script] += 1
    if not counts:
        return DEFAULT_TTS_LANGUAGE

    # Japanese mixes kana with Chinese characters; any kana means Japanese.
    if counts["ja"] and counts["han"]:
        counts["ja"] += counts.pop("han")

    script = counts.most_common(1)[0][0]
    if script == "cyrillic":
        return "uk" if any(char in _UKRAINIAN_LETTERS for char in text) else "ru"
    if script == "latin":
        if any(char in _VIETNAMESE_LETTERS for char in text):
            return "vi"
        return DEFAULT_TTS_LANGUAGE
    if script == "han":
        return "na"
    return script


def resolve_language(language: Optional[str], text: str) -> str:
    """
    Turn the requested language into a Supertonic code (fix for bug C5).

    An empty value or "auto" detects the language from the text; anything
    else is normalized, so an explicit choice always wins over detection.
    """
    if (language or "").strip().lower() in AUTO_DETECT_VALUES:
        return detect_language(text)
    return normalize_language_code(language)


def get_model_family(model_name: str) -> str:
    """Return the voice preset family for a TTS model."""
    model_config = TTS_MODELS.get(model_name)
    return model_config["model_family"] if model_config else "supertonic"


def default_voice_for_model(_model_name: str) -> str:
    """Return the default speaker for the selected TTS model."""
    return DEFAULT_TTS_VOICE


def is_voice_compatible(model_name: str, voice: str) -> bool:
    """Return whether a voice preset can be used with the selected model."""
    return model_name == DEFAULT_TTS_MODEL and voice in VOICE_OPTIONS


def load_tts_model(model_name: str) -> TTSModelRuntime:
    """Load the Supertonic 3 TTS engine."""
    from fastapi import HTTPException

    if model_name in TTS_MODEL_CACHE:
        return TTS_MODEL_CACHE[model_name]

    model_config = TTS_MODELS.get(model_name)
    if not model_config:
        raise HTTPException(status_code=400, detail=f"Unknown TTS model: {model_name}")

    try:
        try:
            from supertonic import TTS
        except ImportError as exc:
            raise TTSBackendUnavailableError(
                "Supertonic backend is not installed. Install it with "
                "`pip install supertonic` or `pip install -r requirements.txt`, "
                "restart the API, then try again."
            ) from exc

        model = TTS(auto_download=True)
        TTS_MODEL_CACHE[model_name] = {
            "model": model,
            "config": model_config,
            "family": "supertonic",
            "loaded": True,
        }
        return TTS_MODEL_CACHE[model_name]

    except TTSBackendUnavailableError as exc:
        raise HTTPException(status_code=501, detail=str(exc))
    except Exception as exc:
        logger.exception("Loading TTS model %s failed", model_name)
        raise HTTPException(
            status_code=500,
            detail="Failed to load the TTS model. See the server log for details.",
        ) from exc


def _normalize_generated_audio(audio: object) -> np.ndarray:
    """Convert model output to a 1-D float32 numpy array in -1..1 range."""
    audio_array = cast(np.ndarray, np.asarray(audio))
    if audio_array.ndim > 1:
        audio_array = np.squeeze(audio_array)
    if audio_array.ndim > 1:
        audio_array = audio_array.reshape(-1)

    if np.issubdtype(audio_array.dtype, np.integer):
        max_value = float(np.iinfo(audio_array.dtype).max)
        audio_array = audio_array.astype(np.float32) / max_value
    else:
        audio_array = audio_array.astype(np.float32)

    return np.nan_to_num(audio_array, nan=0.0, posinf=0.0, neginf=0.0)


def _duration_to_float(
    duration: object, audio_array: np.ndarray, sample_rate: int
) -> float:
    """Normalize Supertonic duration output, falling back to audio length."""
    try:
        duration_value = float(np.asarray(duration).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        duration_value = 0.0

    if duration_value <= 0 and sample_rate > 0:
        duration_value = float(audio_array.shape[0] / sample_rate)
    return duration_value


def _synthesize_with_supertonic(
    model: Any,
    text: str,
    voice: str,
    language: str,
    speed: float,
) -> tuple[np.ndarray, int, float]:
    """Run Supertonic 3 inference."""
    style = model.get_voice_style(voice_name=voice)
    audio, duration = model.synthesize(
        text=text,
        voice_style=style,
        lang=language,
        speed=speed,
        total_steps=SUPERTONIC_TOTAL_STEPS,
    )
    audio_array = _normalize_generated_audio(audio)
    duration_seconds = _duration_to_float(duration, audio_array, SUPERTONIC_SAMPLE_RATE)
    return audio_array, SUPERTONIC_SAMPLE_RATE, duration_seconds


def synthesize_audio(
    text: str,
    model_name: str,
    voice: str = DEFAULT_TTS_VOICE,
    speed: float = 1.0,
    pitch: float = 1.0,
    language: Optional[str] = None,
) -> tuple[np.ndarray, int, float]:
    """
    Synthesize speech from text using Supertonic 3.

    ``pitch`` shifts the voice up or down (0.5-2.0, 1.0 unchanged) with FFmpeg
    after synthesis; the length of the speech stays the same.
    """
    from fastapi import HTTPException

    if abs(pitch - 1.0) >= PITCH_EPSILON and shutil.which("ffmpeg") is None:
        raise HTTPException(
            status_code=501,
            detail="Changing the pitch needs FFmpeg. Install FFmpeg and add it to PATH, or use pitch 1.0.",
        )

    normalized_language = resolve_language(language, text)
    normalized_voice = (voice or "").strip() or DEFAULT_TTS_VOICE
    if not is_voice_compatible(model_name or DEFAULT_TTS_MODEL, normalized_voice):
        normalized_voice = DEFAULT_TTS_VOICE

    try:
        with heavy_job():
            model_data = load_tts_model(model_name or DEFAULT_TTS_MODEL)
            audio_array, sample_rate, duration = _synthesize_with_supertonic(
                model=model_data["model"],
                text=text,
                voice=normalized_voice,
                language=normalized_language,
                speed=speed,
            )
            if abs(pitch - 1.0) >= PITCH_EPSILON:
                audio_array = shift_pitch(audio_array, sample_rate, pitch)
                duration = float(audio_array.shape[0] / sample_rate)

        if audio_array.size == 0:
            raise HTTPException(
                status_code=502, detail="TTS model returned an empty audio array."
            )

        peak = float(np.max(np.abs(audio_array)))
        if peak < 0.001:
            raise HTTPException(
                status_code=502, detail="TTS model returned silent audio."
            )
        if peak > 1.0:
            audio_array = audio_array / peak

        if duration <= 0:
            duration = float(audio_array.shape[0] / sample_rate)
        if duration <= 0:
            raise HTTPException(
                status_code=502, detail="TTS model returned zero-duration audio."
            )

        return audio_array, sample_rate, duration

    except TTSBackendUnavailableError as exc:
        raise HTTPException(status_code=501, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("TTS synthesis failed")
        raise HTTPException(
            status_code=500,
            detail="TTS synthesis failed. See the server log for details.",
        ) from exc


def save_audio_to_file(
    audio_data: np.ndarray,
    sample_rate: int,
    tts_id: str,
    output_dir: Path,
    output_format: str = "wav",
) -> str:
    """Save audio data to a WAV or MP3 file inside ``output_dir``."""
    file_path = output_dir / f"{tts_id}.{output_format}"
    safe_audio = np.nan_to_num(audio_data, nan=0.0, posinf=0.0, neginf=0.0)
    if safe_audio.size == 0 or float(np.max(np.abs(safe_audio))) < 0.001:
        raise ValueError("Cannot save empty or silent TTS audio")

    pcm_audio = (np.clip(safe_audio, -1.0, 1.0) * 32767).astype(np.int16)
    wav_path = output_dir / f"{tts_id}.wav"
    wavfile.write(str(wav_path), sample_rate, pcm_audio)

    if output_format == "wav":
        return str(wav_path)

    from pydub import AudioSegment

    AudioSegment.from_file(wav_path, format="wav").export(file_path, format="mp3")
    if wav_path != file_path:
        try:
            os.remove(wav_path)
        except OSError:
            pass
    return str(file_path)


def get_available_models() -> list[TTSModelInfo]:
    """Get list of available TTS models."""
    return [
        TTSModelInfo(
            id=model_id,
            name=config["name"],
            description=config["description"],
            sample_rate=config["sample_rate"],
            languages=config["languages"],
            model_family=config["model_family"],
            supports_instructions=config["supports_instructions"],
            supports_voice_presets=config["supports_voice_presets"],
            requires_reference_audio=config["requires_reference_audio"],
            features=config["features"],
        )
        for model_id, config in TTS_MODELS.items()
    ]


def get_available_voices() -> list[TTSVoiceInfo]:
    """Get list of available voices."""
    return [
        TTSVoiceInfo(
            id=voice_id,
            name=config["name"],
            language=config["language"],
            model_family=config["model_family"],
            description=config["description"],
            native_language=config["native_language"],
        )
        for voice_id, config in VOICE_OPTIONS.items()
    ]


async def process_tts(
    text: str,
    model: str = DEFAULT_TTS_MODEL,
    voice: str = DEFAULT_TTS_VOICE,
    speed: float = 1.0,
    pitch: float = 1.0,
    language: Optional[str] = None,
    output_format: str = "wav",
) -> tuple[str, bytes, float, int]:
    """Process a TTS request."""
    from fastapi import HTTPException

    normalized_text = (text or "").strip()
    if not normalized_text:
        raise HTTPException(
            status_code=400, detail="Text is required for TTS synthesis."
        )

    if len(normalized_text) > 5000:
        raise HTTPException(
            status_code=400, detail="Text too long. Maximum 5000 characters."
        )

    if speed < 0.7 or speed > 2.0:
        raise HTTPException(status_code=400, detail="Speed must be between 0.7 and 2.0")

    if pitch < 0.5 or pitch > 2.0:
        raise HTTPException(status_code=400, detail="Pitch must be between 0.5 and 2.0")

    if model not in TTS_MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")

    # Empty or "auto" detects from the text instead of defaulting to English
    # (bug C5). The resolved code is also what the history entry records.
    normalized_language = resolve_language(language, normalized_text)
    normalized_voice = (voice or "").strip() or DEFAULT_TTS_VOICE
    if not is_voice_compatible(model, normalized_voice):
        normalized_voice = DEFAULT_TTS_VOICE

    # Synthesis, file conversion, storage and database calls all block, so
    # they run in a worker thread (bug C2).
    return await run_in_threadpool(
        _synthesize_and_store,
        text=normalized_text,
        model=model,
        voice=normalized_voice,
        speed=speed,
        pitch=pitch,
        language=normalized_language,
        output_format=output_format,
    )


def _synthesize_and_store(
    text: str,
    model: str,
    voice: str,
    speed: float,
    pitch: float,
    language: str,
    output_format: str,
) -> tuple[str, bytes, float, int]:
    """Synthesize, store the audio and save the history entry. Blocking."""
    tts_id = str(uuid.uuid4())
    normalized_text, normalized_voice, normalized_language = text, voice, language

    audio_data, sample_rate, duration = synthesize_audio(
        text=normalized_text,
        model_name=model,
        voice=normalized_voice,
        speed=speed,
        pitch=pitch,
        language=normalized_language,
    )

    with workspace("tts-") as work:
        file_path = save_audio_to_file(
            audio_data=audio_data,
            sample_rate=sample_rate,
            tts_id=tts_id,
            output_dir=work,
            output_format=output_format,
        )
        audio_bytes = Path(file_path).read_bytes()

    file_key = keys.tts_key(tts_id, output_format)
    get_storage().put_bytes(
        file_key,
        audio_bytes,
        content_type="audio/wav" if output_format == "wav" else "audio/mpeg",
    )

    tts_cache[tts_id] = TTSCacheEntry(
        id=tts_id,
        text=normalized_text,
        model=model,
        voice=normalized_voice,
        speed=speed,
        pitch=pitch,
        language=normalized_language,
        duration=duration,
        sample_rate=sample_rate,
        created_at=datetime.now().isoformat(),
        file_key=file_key,
        output_format=cast(Any, output_format),
    )

    return tts_id, audio_bytes, duration, sample_rate
