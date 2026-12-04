"""
Translation service for timestamp-preserving transcript translation.
"""

import logging
from datetime import datetime
from typing import Any, Optional, TypedDict, cast

import numpy as np

from app.config import settings
from app.services.audio_fit import build_speech_track
from app.models.transcription import (
    TranscriptionSegment,
    TranslationLanguageInfo,
    TranslationModelInfo,
)
from app.services.tts_service import (
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    normalize_language_code as normalize_tts_language_code,
    synthesize_audio,
)
from app.concurrency import heavy_job
from app.storage import get_storage, keys
from app.storage.workspace import workspace

logger = logging.getLogger("syncra")

DEFAULT_TRANSLATION_MODEL = settings.TRANSLATION_MODEL
DEFAULT_TRANSLATION_SOURCE_LANGUAGE = "en"
DEFAULT_TRANSLATION_TARGET_LANGUAGE = "es"
DEFAULT_TRANSLATION_COMPUTE_TYPE = "int8"
DEFAULT_TRANSLATION_TOKENIZER = "facebook/nllb-200-distilled-600M"


class TranslationLanguage(TypedDict):
    """Static metadata for a supported translation language."""

    code: str
    name: str
    nllb_code: str
    tts_supported: bool


class TranslationRuntime(TypedDict):
    """Loaded translation backend."""

    translator: Any
    tokenizer: Any


TRANSLATION_LANGUAGES: list[TranslationLanguage] = [
    {"code": "en", "name": "English", "nllb_code": "eng_Latn", "tts_supported": True},
    {"code": "es", "name": "Spanish", "nllb_code": "spa_Latn", "tts_supported": True},
    {"code": "fr", "name": "French", "nllb_code": "fra_Latn", "tts_supported": True},
    {"code": "de", "name": "German", "nllb_code": "deu_Latn", "tts_supported": True},
    {"code": "ja", "name": "Japanese", "nllb_code": "jpn_Jpan", "tts_supported": True},
    {"code": "ko", "name": "Korean", "nllb_code": "kor_Hang", "tts_supported": True},
    {
        "code": "pt",
        "name": "Portuguese",
        "nllb_code": "por_Latn",
        "tts_supported": True,
    },
    {"code": "ru", "name": "Russian", "nllb_code": "rus_Cyrl", "tts_supported": True},
    {"code": "ar", "name": "Arabic", "nllb_code": "arb_Arab", "tts_supported": True},
    {"code": "hi", "name": "Hindi", "nllb_code": "hin_Deva", "tts_supported": True},
    {"code": "it", "name": "Italian", "nllb_code": "ita_Latn", "tts_supported": True},
    {"code": "nl", "name": "Dutch", "nllb_code": "nld_Latn", "tts_supported": True},
    {"code": "pl", "name": "Polish", "nllb_code": "pol_Latn", "tts_supported": True},
    {"code": "tr", "name": "Turkish", "nllb_code": "tur_Latn", "tts_supported": True},
    {"code": "uk", "name": "Ukrainian", "nllb_code": "ukr_Cyrl", "tts_supported": True},
    {
        "code": "vi",
        "name": "Vietnamese",
        "nllb_code": "vie_Latn",
        "tts_supported": True,
    },
    # Subtitles only: Supertonic has no Chinese voice. Listed so Chinese
    # transcripts, which Whisper produces, can be translated.
    {
        "code": "zh",
        "name": "Chinese (Simplified)",
        "nllb_code": "zho_Hans",
        "tts_supported": False,
    },
]

LANGUAGE_ALIASES = {
    "eng": "en",
    "english": "en",
    "spa": "es",
    "spanish": "es",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "jpn": "ja",
    "japanese": "ja",
    "kor": "ko",
    "korean": "ko",
    "ara": "ar",
    "arabic": "ar",
    "hin": "hi",
    "hindi": "hi",
    "ita": "it",
    "italian": "it",
    "nld": "nl",
    "dut": "nl",
    "dutch": "nl",
    "pol": "pl",
    "polish": "pl",
    "por": "pt",
    "portuguese": "pt",
    "rus": "ru",
    "russian": "ru",
    "tur": "tr",
    "turkish": "tr",
    "ukr": "uk",
    "ukrainian": "uk",
    "vie": "vi",
    "vietnamese": "vi",
    "zho": "zh",
    "chi": "zh",
    "cmn": "zh",
    "chinese": "zh",
}

TRANSLATION_MODEL_CACHE: dict[str, TranslationRuntime] = {}


class TranslationBackendUnavailableError(RuntimeError):
    """Raised when the configured translation backend is unavailable."""


def normalize_translation_language_code(language: Optional[str]) -> str:
    """Normalize user-facing language input into a supported app language code."""
    normalized = (language or "").strip().lower().replace("_", "-")
    if not normalized:
        return DEFAULT_TRANSLATION_SOURCE_LANGUAGE
    normalized = normalized.split("-")[0]
    normalized = LANGUAGE_ALIASES.get(normalized, normalized)
    if normalized not in {item["code"] for item in TRANSLATION_LANGUAGES}:
        raise ValueError(f"Unsupported translation language: {language}")
    return normalized


def get_language_config(language: Optional[str]) -> TranslationLanguage:
    """Return metadata for a supported translation language."""
    normalized = normalize_translation_language_code(language)
    for item in TRANSLATION_LANGUAGES:
        if item["code"] == normalized:
            return item
    raise ValueError(f"Unsupported translation language: {language}")


def get_available_translation_models() -> list[TranslationModelInfo]:
    """Return available translation model metadata."""
    languages = [
        TranslationLanguageInfo(
            code=item["code"],
            name=item["name"],
            nllb_code=item["nllb_code"],
            tts_supported=item["tts_supported"],
        )
        for item in TRANSLATION_LANGUAGES
    ]
    return [
        TranslationModelInfo(
            id=DEFAULT_TRANSLATION_MODEL,
            name="NLLB-200 Distilled 600M CT2 int8",
            description=(
                "CPU-focused CTranslate2/int8 multilingual translation for "
                "timestamp-preserving transcript translation."
            ),
            device="cpu",
            compute_type=DEFAULT_TRANSLATION_COMPUTE_TYPE,
            languages=languages,
        )
    ]


def _load_translation_model(model_name: Optional[str] = None) -> TranslationRuntime:
    """Load and cache the CTranslate2 translator and tokenizer."""
    selected_model = model_name or DEFAULT_TRANSLATION_MODEL
    if selected_model in TRANSLATION_MODEL_CACHE:
        return TRANSLATION_MODEL_CACHE[selected_model]

    try:
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise TranslationBackendUnavailableError(
            "Translation backend is not installed. Install it with "
            "`pip install -r requirements.txt`, restart the API, then try again."
        ) from exc

    try:
        model_path = snapshot_download(repo_id=selected_model)
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TRANSLATION_TOKENIZER)

        translator = ctranslate2.Translator(
            model_path,
            device="cpu",
            compute_type=DEFAULT_TRANSLATION_COMPUTE_TYPE,
        )
    except Exception as exc:
        logger.exception("Loading translation model %s failed", selected_model)
        raise TranslationBackendUnavailableError(
            f"Failed to load translation model '{selected_model}'. "
            "See the server log for details."
        ) from exc

    TRANSLATION_MODEL_CACHE[selected_model] = {
        "translator": translator,
        "tokenizer": tokenizer,
    }
    return TRANSLATION_MODEL_CACHE[selected_model]


@heavy_job()
def _translate_texts(
    texts: list[str],
    source_language: str,
    target_language: str,
    model_name: Optional[str] = None,
) -> list[str]:
    """Translate a batch of texts with CTranslate2 while preserving ordering."""
    if not texts:
        return []

    runtime = _load_translation_model(model_name)
    translator = runtime["translator"]
    tokenizer = runtime["tokenizer"]
    source_nllb = get_language_config(source_language)["nllb_code"]
    target_nllb = get_language_config(target_language)["nllb_code"]

    tokenizer.src_lang = source_nllb
    source_batches = []
    target_prefixes = []
    text_index_by_batch = []

    for index, text in enumerate(texts):
        normalized_text = (text or "").strip()
        if not normalized_text:
            continue
        token_ids = tokenizer.encode(normalized_text)
        source_batches.append(tokenizer.convert_ids_to_tokens(token_ids))
        target_prefixes.append([target_nllb])
        text_index_by_batch.append(index)

    translated = ["" for _ in texts]
    if not source_batches:
        return translated

    results = translator.translate_batch(
        source_batches,
        target_prefix=target_prefixes,
        beam_size=1,
        batch_type="tokens",
        max_batch_size=2048,
    )

    for batch_index, result in enumerate(results):
        tokens = list(result.hypotheses[0])
        if tokens and tokens[0] == target_nllb:
            tokens = tokens[1:]
        token_ids = tokenizer.convert_tokens_to_ids(tokens)
        translated[text_index_by_batch[batch_index]] = tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        ).strip()

    return translated


def _build_translation_segments(
    source_segments: list[dict[str, Any]],
    translated_texts: list[str],
) -> list[dict[str, Any]]:
    """Copy timing from source segments and replace only the text."""
    segments = []
    for index, segment in enumerate(source_segments):
        segments.append(
            {
                "id": int(segment.get("id", index)),
                "start": float(segment.get("start", 0)),
                "end": float(segment.get("end", 0)),
                "text": translated_texts[index]
                if index < len(translated_texts)
                else "",
            }
        )
    return segments


def translate_transcription(
    transcription: dict[str, Any],
    target_language: str,
    source_language: Optional[str] = None,
    model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Translate and persist a transcription track."""
    result = cast(dict[str, Any], transcription.get("result") or {})
    source = normalize_translation_language_code(
        source_language or cast(Optional[str], result.get("language")) or "en"
    )
    target = normalize_translation_language_code(target_language)
    selected_model = model_name or DEFAULT_TRANSLATION_MODEL

    source_segments = [
        cast(dict[str, Any], segment)
        for segment in result.get("segments", [])
        if isinstance(segment, dict)
    ]

    if source_segments:
        translated_texts = _translate_texts(
            [str(segment.get("text", "")) for segment in source_segments],
            source_language=source,
            target_language=target,
            model_name=selected_model,
        )
        translated_segments = _build_translation_segments(
            source_segments, translated_texts
        )
        translated_text = " ".join(
            segment["text"].strip()
            for segment in translated_segments
            if segment["text"].strip()
        )
    else:
        source_text = str(result.get("text", "")).strip()
        translated_text = (
            _translate_texts([source_text], source, target, selected_model)[0]
            if source_text
            else ""
        )
        translated_segments = []

    translation = {
        "language": target,
        "source_language": source,
        "model": selected_model,
        "text": translated_text,
        "segments": translated_segments,
        "created_at": datetime.now().isoformat(),
    }

    translations = cast(
        dict[str, dict[str, Any]],
        transcription.setdefault("translations", {}),
    )
    previous = translations.get(target)
    if previous:
        for key in (
            "tts_audio_path",
            "tts_voice",
            "tts_model",
            "tts_speed",
            "tts_duration",
            "tts_sample_rate",
            "tts_fit_report",
        ):
            if key in previous:
                translation[key] = previous[key]

    translations[target] = translation
    return translation


def get_translation_or_none(
    transcription: dict[str, Any],
    language: Optional[str],
) -> Optional[dict[str, Any]]:
    """Return a saved translation by app language code."""
    if not language or language == "original":
        return None
    target = normalize_translation_language_code(language)
    translations = cast(
        dict[str, dict[str, Any]], transcription.get("translations") or {}
    )
    return translations.get(target)


@heavy_job()
def generate_translation_tts_audio(
    transcription_id: str,
    transcription: dict[str, Any],
    target_language: str,
    tts_model: str = DEFAULT_TTS_MODEL,
    voice: str = DEFAULT_TTS_VOICE,
    speed: float = 1.0,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Generate timestamp-aligned TTS audio for a saved translation."""
    target = normalize_translation_language_code(target_language)
    if not get_language_config(target)["tts_supported"]:
        raise ValueError(
            f"No text-to-speech voice for '{target}'. This language is subtitles only."
        )
    translation = get_translation_or_none(transcription, target)
    if not translation:
        raise ValueError(f"No saved translation for language '{target}'")

    storage = get_storage()
    existing_audio = translation.get("tts_audio_path")
    if existing_audio and not replace_existing and storage.exists(str(existing_audio)):
        return translation

    segments = [
        TranscriptionSegment(
            id=int(segment["id"]),
            start=float(segment["start"]),
            end=float(segment["end"]),
            text=str(segment["text"]),
        )
        for segment in translation.get("segments", [])
    ]
    if not segments:
        raise ValueError("Translated audio requires timestamped translated segments.")

    base_duration_ms = int(max(segment.end for segment in segments) * 1000)
    normalized_tts_language = normalize_tts_language_code(target)

    def synthesize(text: str) -> tuple[np.ndarray, int]:
        audio_data, sample_rate, _duration = synthesize_audio(
            text=text,
            model_name=tts_model,
            voice=voice,
            speed=speed,
            pitch=1.0,
            language=normalized_tts_language,
        )
        return audio_data, sample_rate

    # Lines may use the silence before the next line, are time-stretched
    # without a pitch change if needed, and are only shortened as a last
    # resort, which the report records (bug C10).
    audio_track, fit_report, total_sample_rate = build_speech_track(
        segments, synthesize, base_duration_ms, can_extend=True
    )

    # Stored under the project, not the TTS folder, so it can never show up as
    # a TTS history entry (bug C3).
    audio_key = keys.translation_audio_key(transcription_id, target)
    with workspace("translation-audio-") as work:
        audio_path = work / keys.key_filename(audio_key)
        audio_track.export(audio_path, format="wav")
        storage.put_file(audio_key, audio_path, content_type="audio/wav")

    translation["tts_audio_path"] = audio_key
    translation["tts_voice"] = voice
    translation["tts_model"] = tts_model
    translation["tts_speed"] = speed
    translation["tts_duration"] = max(0.0, len(audio_track) / 1000)
    translation["tts_sample_rate"] = total_sample_rate or 44100
    translation["tts_fit_report"] = fit_report.to_dict()
    return translation
