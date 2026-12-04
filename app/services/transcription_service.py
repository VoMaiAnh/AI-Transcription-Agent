"""
Transcription service for audio/video to text conversion
"""

import functools
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict

from fastapi.concurrency import run_in_threadpool

from app.concurrency import heavy_job
from app.config import settings
from app.models.transcription import (
    TranscriptionResult,
    TranscriptionSegment,
    STTModelInfo,
)
from app.records import save_transcription
from app.services import parakeet_service
from app.storage import get_storage, guess_media_type, keys
from app.storage.workspace import workspace
from app.utils.file_utils import safe_remove_file, sanitize_filename

logger = logging.getLogger("syncra")

ModelType = Literal["whisper", "parakeet"]


class STTModelConfig(TypedDict):
    """Static metadata for a supported transcription model."""

    type: ModelType
    name: str
    description: str


# STT Models configuration
STT_MODELS: dict[str, STTModelConfig] = {
    # Whisper models
    "whisper-tiny": {
        "type": "whisper",
        "name": "Whisper Tiny",
        "description": "Fastest, lowest accuracy",
    },
    "whisper-base": {
        "type": "whisper",
        "name": "Whisper Base",
        "description": "Fast, decent accuracy",
    },
    "whisper-small": {
        "type": "whisper",
        "name": "Whisper Small",
        "description": "Balanced speed and accuracy",
    },
    "whisper-medium": {
        "type": "whisper",
        "name": "Whisper Medium",
        "description": "Good accuracy, slower",
    },
    "whisper-large": {
        "type": "whisper",
        "name": "Whisper Large",
        "description": "Best accuracy, slowest",
    },
    # NVIDIA Parakeet TDT, run with ONNX Runtime through onnx-asr
    "parakeet-tdt-0.6b": {
        "type": "parakeet",
        "name": "Parakeet TDT 0.6B v3",
        "description": (
            "NVIDIA Parakeet on ONNX Runtime: 25 European languages, "
            "word-level timing for subtitles, fast on CPU"
        ),
    },
}


@functools.cache
def get_device() -> str:
    """
    Return "cuda" when torch sees a GPU, otherwise "cpu".

    torch is imported here on first use instead of when this module loads, so
    the API, the scripts and the tests start without paying for it.
    """
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# Model caches
MODEL_CACHE: dict[str, Any] = {}

ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
ALLOWED_EXTENSIONS = ALLOWED_AUDIO_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS
UPLOAD_CHUNK_SIZE = 1024 * 1024


def load_whisper_model(model_size: Optional[str] = None) -> Any:
    """
    Load the Whisper model with caching

    Args:
        model_size: Size of the Whisper model to load

    Returns:
        Loaded Whisper model
    """
    if model_size and model_size.startswith("whisper-"):
        model_size = model_size.replace("whisper-", "")
    model_size = model_size or settings.WHISPER_MODEL
    cache_key = f"whisper-{model_size}"

    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    import whisper

    model = whisper.load_model(model_size, device=get_device())
    MODEL_CACHE[cache_key] = model

    return model


def transcribe_with_whisper(
    file_path: str,
    language: Optional[str] = None,
    model_size: Optional[str] = None,
    task: str = "transcribe",
) -> TranscriptionResult:
    """
    Transcribe audio file using Whisper model

    Args:
        file_path: Path to audio file
        language: Language code for transcription
        model_size: Whisper model size to use
        task: Task type (transcribe or translate)

    Returns:
        TranscriptionResult with text, language, and segments
    """
    import whisper

    model = load_whisper_model(model_size)
    # Decodes any audio or video file to 16 kHz mono with FFmpeg.
    audio = whisper.load_audio(file_path)

    # Half precision is only supported, and much faster, on the GPU.
    result = whisper.transcribe(
        model, audio, language=language, task=task, fp16=get_device() == "cuda"
    )

    # Convert segments to Pydantic models
    segments = [
        TranscriptionSegment(
            id=seg.get("id", i),
            start=seg.get("start", 0),
            end=seg.get("end", 0),
            text=seg.get("text", ""),
        )
        for i, seg in enumerate(result.get("segments", []))
    ]

    return TranscriptionResult(
        text=result["text"],
        language=result.get("language"),
        segments=segments,
        model_type="whisper",
    )


def transcribe_with_parakeet(
    file_path: str, language: Optional[str] = None, model_name: Optional[str] = None
) -> TranscriptionResult:
    """
    Transcribe a file with NVIDIA Parakeet TDT 0.6B v3 (ONNX Runtime).

    Args:
        file_path: Path to the audio or video file
        language: Optional language code (checked, not required)
        model_name: Parakeet model name

    Returns:
        TranscriptionResult with text, language, and subtitle-sized segments
    """
    return parakeet_service.transcribe_with_parakeet(
        audio_path=file_path, language=language, model_name=model_name
    )


def get_model_type(model: str) -> ModelType:
    """
    Determine model type from model name

    Args:
        model: Model name

    Returns:
        Model type ('whisper' or 'parakeet')
    """
    if model in STT_MODELS:
        return STT_MODELS[model]["type"]
    if model.startswith("whisper") or model in [
        "tiny",
        "base",
        "small",
        "medium",
        "large",
    ]:
        return "whisper"
    if "parakeet" in model.lower():
        return "parakeet"
    return "whisper"


def get_available_models() -> list[STTModelInfo]:
    """Get list of available STT models"""
    return [
        STTModelInfo(
            id=model_id,
            name=config["name"],
            type=config["type"],
            description=config["description"],
        )
        for model_id, config in STT_MODELS.items()
    ]


def format_supported_extensions() -> str:
    """Return supported extensions as a stable, readable string."""
    return ", ".join(sorted(ALLOWED_EXTENSIONS))


async def save_upload_file(file: Any, destination: Path) -> int:
    """
    Stream an uploaded file to disk while enforcing the configured size limit.

    Args:
        file: UploadFile to save
        destination: Final destination path

    Returns:
        Number of bytes written
    """
    from fastapi import HTTPException

    total_size = 0
    destination.parent.mkdir(parents=True, exist_ok=True)

    with open(destination, "wb") as output:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break

            total_size += len(chunk)
            if total_size > settings.MAX_FILE_SIZE:
                output.close()
                safe_remove_file(str(destination))
                max_mb = settings.MAX_FILE_SIZE / (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum size is {max_mb:.0f} MB.",
                )

            # Disk writes can stall on slow drives; keep them off the event loop.
            await run_in_threadpool(output.write, chunk)

    if total_size == 0:
        safe_remove_file(str(destination))
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    return total_size


# Both models decode the upload themselves, audio or video, with FFmpeg through
# Whisper's ``load_audio``. That replaced the separate moviepy extraction and
# pydub WAV conversion. These two helpers turn its failures into clear errors.


def _is_ffmpeg_missing(exc: Exception) -> bool:
    """True when decoding failed because the ffmpeg binary is not on PATH."""
    return isinstance(exc, FileNotFoundError) and shutil.which("ffmpeg") is None


def _is_decode_failure(exc: Exception) -> bool:
    """True for Whisper's ``load_audio`` error on a file FFmpeg cannot read."""
    return isinstance(exc, RuntimeError) and str(exc).startswith("Failed to load audio")


async def process_transcription(
    file: Any,
    language: Optional[str] = None,
    model: Optional[str] = None,
    task: str = "transcribe",
) -> tuple[str, dict[str, Any], list[str]]:
    """
    Process a file for transcription

    The upload is processed in a scratch folder. Only after the model succeeds
    is the source copied to object storage and the record saved.

    Args:
        file: UploadFile to transcribe
        language: Language code
        model: Model to use
        task: Task type

    Returns:
        Tuple of (transcription_id, result dict, files_to_cleanup). The cleanup
        list is always empty now; it is kept for API compatibility.
    """
    from fastapi import HTTPException

    # Validate file type
    safe_filename = sanitize_filename(getattr(file, "filename", None))
    file_extension = Path(safe_filename).suffix.lower()

    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Supported formats: {format_supported_extensions()}",
        )

    # Determine model and model type
    model = model or f"whisper-{settings.WHISPER_MODEL}"
    model_type = get_model_type(model)

    if task not in {"transcribe", "translate"}:
        raise HTTPException(
            status_code=400, detail="Task must be 'transcribe' or 'translate'"
        )

    if task == "translate" and model_type != "whisper":
        raise HTTPException(
            status_code=400, detail="Translate task is only supported by Whisper models"
        )

    # Validate model
    if model not in STT_MODELS and model_type == "whisper":
        if model in ["tiny", "base", "small", "medium", "large"]:
            model = f"whisper-{model}"
        elif not model.startswith("whisper-"):
            raise HTTPException(status_code=400, detail=f"Unknown model: {model}")

    # Reject unsupported Parakeet models or languages before any processing.
    if model_type == "parakeet":
        try:
            parakeet_service.resolve_model_name(model)
            parakeet_service.validate_language(language)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    transcription_id = str(uuid.uuid4())

    try:
        with workspace("transcribe-") as work:
            file_path = work / safe_filename
            saved_size = await save_upload_file(file, file_path)
            # Everything after the upload blocks (decoding, the model,
            # storage and database calls), so it runs in a worker thread and
            # the event loop keeps serving other requests (bug C2).
            transcription_data = await run_in_threadpool(
                _transcribe_saved_upload,
                transcription_id=transcription_id,
                file_path=file_path,
                safe_filename=safe_filename,
                saved_size=saved_size,
                language=language,
                model=model,
                model_type=model_type,
                task=task,
            )
        return transcription_id, transcription_data, []

    except HTTPException:
        raise
    except parakeet_service.ParakeetUnavailableError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except Exception as e:
        if _is_ffmpeg_missing(e):
            raise HTTPException(
                status_code=500,
                detail="FFmpeg is not installed. Install FFmpeg and add it to PATH to process media files.",
            ) from e
        if _is_decode_failure(e):
            logger.warning("Could not decode %s: %s", safe_filename, e)
            raise HTTPException(
                status_code=400,
                detail="Could not read audio from this file. It may be damaged or have no audio track.",
            ) from e
        # The raw error can hold server paths or model internals, so it only
        # goes to the log.
        logger.exception("Transcription of %s failed", safe_filename)
        raise HTTPException(
            status_code=500,
            detail="Transcription failed. See the server log for details.",
        ) from e


def _transcribe_saved_upload(
    transcription_id: str,
    file_path: Path,
    safe_filename: str,
    saved_size: int,
    language: Optional[str],
    model: str,
    model_type: ModelType,
    task: str,
) -> dict[str, Any]:
    """
    Run the model on a saved upload, store the source and save the record.

    Blocking; call it from a worker thread. If saving fails after the source
    was stored, the stored source is removed again.
    """
    file_extension = file_path.suffix.lower()
    is_video = file_extension in ALLOWED_VIDEO_EXTENSIONS
    source_key = keys.source_key(transcription_id, safe_filename)
    storage = get_storage()

    with heavy_job():
        start_time = datetime.now()
        if model_type == "parakeet":
            result = transcribe_with_parakeet(
                str(file_path), language=language, model_name=model
            )
        else:
            result = transcribe_with_whisper(
                str(file_path), language=language, model_size=model, task=task
            )
        time_taken = (datetime.now() - start_time).total_seconds()

    transcription_data: dict[str, Any] = {
        "id": transcription_id,
        "filename": safe_filename,
        "result": {
            "text": result.text,
            "language": result.language,
            "segments": [
                {"id": s.id, "start": s.start, "end": s.end, "text": s.text}
                for s in result.segments
            ],
            "model_type": result.model_type,
        },
        "created_at": datetime.now().isoformat(),
        "is_video": is_video,
        "source_path": source_key,
        "source_size": saved_size,
        "subtitle_paths": {},
        "media_paths": {},
        "translations": {},
        "model_used": model,
        "model_type": model_type,
        "time_taken": round(time_taken, 2),
    }

    # Keep the original for later subtitle embedding and dubbing.
    storage.put_file(
        source_key, file_path, content_type=guess_media_type(safe_filename)
    )
    try:
        save_transcription(transcription_data)
    except Exception:
        storage.delete(source_key)
        raise
    return transcription_data
