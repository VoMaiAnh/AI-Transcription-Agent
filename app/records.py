"""
Archive record stores (transcriptions and TTS history).

Kept free of ML imports so scripts such as the legacy-archive migration can use
them without loading PyTorch or Whisper.
"""

from datetime import datetime
from typing import Any

from app.db import RecordStore, transcriptions_table, tts_results_table
from app.models.tts import TTSCacheEntry
from app.storage import get_storage, keys


def _transcription_columns(document: dict[str, Any]) -> dict[str, Any]:
    """Columns copied out of the JSON document for sorting and filtering."""
    return {
        "filename": str(document.get("filename") or ""),
        "created_at": str(document.get("created_at") or datetime.now().isoformat()),
        "is_video": bool(document.get("is_video")),
        "model_used": str(document.get("model_used") or ""),
    }


def _tts_columns(document: dict[str, Any]) -> dict[str, Any]:
    """Columns copied out of the JSON document for sorting."""
    return {
        "created_at": str(document.get("created_at") or datetime.now().isoformat()),
        "model": str(document.get("model") or ""),
    }


# Transcription records. The name is kept from the old in-memory dict so
# existing callers keep working. Records are dicts whose "source_path",
# "subtitle_paths", "media_paths" and translation "tts_audio_path" values are
# storage keys, not filesystem paths.
transcription_cache: RecordStore[dict[str, Any]] = RecordStore(
    transcriptions_table,
    encode=dict,
    decode=lambda document: document,
    columns=_transcription_columns,
)

# TTS history.
tts_cache: RecordStore[TTSCacheEntry] = RecordStore(
    tts_results_table,
    encode=lambda entry: entry.model_dump(),
    decode=lambda document: TTSCacheEntry(**document),
    columns=_tts_columns,
)


def save_transcription(transcription: dict[str, Any]) -> None:
    """Persist a changed transcription record."""
    transcription_cache[str(transcription["id"])] = transcription


def delete_transcription_record(transcription_id: str) -> None:
    """Delete a record and every stored file under its project prefix."""
    get_storage().delete_prefix(keys.project_prefix(transcription_id))
    del transcription_cache[transcription_id]


def delete_tts_record(tts_id: str) -> None:
    """Delete a TTS history entry and its stored audio."""
    entry = tts_cache[tts_id]
    if entry.file_key:
        get_storage().delete(entry.file_key)
    del tts_cache[tts_id]
