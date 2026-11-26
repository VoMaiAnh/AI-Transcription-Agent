"""
Transcription service for audio/video to text conversion
"""

import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict

import torch
import whisper
from fastapi.concurrency import run_in_threadpool
from pydub import AudioSegment

from app.concurrency import heavy_job
from app.config import settings
from app.models.transcription import (
    TranscriptionResult,
    TranscriptionSegment,
    STTModelInfo,
)
from app.records import save_transcription
from app.storage import get_storage, guess_media_type, keys
from app.storage.workspace import workspace
from app.utils.file_utils import safe_remove_file, sanitize_filename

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
    # Parakeet TDT models (CPU-optimized)
    "parakeet-tdt-0.6b": {
        "type": "parakeet",
        "name": "Parakeet TDT 0.6B v3",
        "description": "NVIDIA Parakeet, 24+ languages, precise timestamps, CPU-friendly",
    },
}

# Device detection
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model caches
MODEL_CACHE: dict[str, Any] = {}
PARAKEET_MODEL_CACHE: dict[str, Any] = {}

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

    model = whisper.load_model(model_size, device=DEVICE)
    MODEL_CACHE[cache_key] = model

    return model


def load_parakeet_model(model_name: Optional[str] = None) -> Any:
    """
    Load Parakeet TDT model with caching.
    CPU-optimized using ONNX Runtime.

    Args:
        model_name: Name of the Parakeet model to load

    Returns:
        Loaded Parakeet model/pipeline

    Raises:
        HTTPException: If model loading fails
    """
    from fastapi import HTTPException

    model_name = model_name or "nvidia/parakeet-tdt-0.6b-v3"

    # Normalize model name
    if model_name in ["parakeet-tdt-0.6b", "parakeet-tdt-0.6b-v3"]:
        model_name = "nvidia/parakeet-tdt-0.6b-v3"

    cache_key = model_name

    if cache_key in PARAKEET_MODEL_CACHE:
        return PARAKEET_MODEL_CACHE[cache_key]

    try:
        from app.services.parakeet_service import load_parakeet_model as load_model

        model = load_model(model_name)
        PARAKEET_MODEL_CACHE[cache_key] = model
        return model

    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="Parakeet model not installed. Install with: pip install optimum[onnxruntime] transformers torch soundfile scipy",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load Parakeet model: {str(e)}"
        )


def convert_to_wav(file_path: str) -> str:
    """
    Convert audio file to WAV format (16kHz mono)

    Args:
        file_path: Path to audio file

    Returns:
        Path to converted WAV file

    Raises:
        HTTPException: If ffmpeg is not available
    """
    from fastapi import HTTPException

    if not AudioSegment.converter:
        raise HTTPException(
            status_code=500,
            detail="ffmpeg is not installed. Please install ffmpeg to process audio files.",
        )

    audio = AudioSegment.from_file(file_path)
    wav_path = file_path.replace(os.path.splitext(file_path)[1], ".wav")
    audio.export(wav_path, format="wav", parameters=["-ar", "16000", "-ac", "1"])
    return wav_path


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
    model = load_whisper_model(model_size)
    audio = whisper.load_audio(file_path)

    result = whisper.transcribe(model, audio, language=language, task=task, fp16=False)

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
    Transcribe audio file using Parakeet TDT model.
    CPU-optimized with chunked inference for long audio.

    Args:
        file_path: Path to audio file
        language: Language code for transcription
        model_name: Parakeet model name

    Returns:
        TranscriptionResult with text, language, and segments
    """
    from app.services.parakeet_service import transcribe_with_parakeet as transcribe

    return transcribe(
        audio_path=file_path,
        language=language,
        model_name=model_name,
        chunk_length=30.0,  # 30 second chunks
        return_timestamps=True,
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


def extract_audio_from_video(video_path: str) -> str:
    """
    Extract audio from video file

    Args:
        video_path: Path to video file

    Returns:
        Path to extracted audio file

    Raises:
        HTTPException: If extraction fails
    """
    from fastapi import HTTPException

    audio_path = str(video_path) + ".wav"

    try:
        import moviepy.editor as mp

        video = mp.VideoFileClip(str(video_path))
        video.audio.write_audiofile(
            audio_path, codec="pcm_s16le", verbose=False, logger=None
        )
        video.close()
        return audio_path
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting audio: {str(e)}")


def _prepare_audio(file_path: Path, file_extension: str, is_video: bool) -> str:
    """Return a 16 kHz mono WAV path for the models, created next to the source."""
    if is_video:
        return extract_audio_from_video(str(file_path))
    if file_extension != ".wav":
        return convert_to_wav(str(file_path))
    return str(file_path)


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

    transcription_id = str(uuid.uuid4())

    try:
        with workspace("transcribe-") as work:
            file_path = work / safe_filename
            saved_size = await save_upload_file(file, file_path)
            # Everything after the upload blocks (audio conversion, the model,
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
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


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
        audio_path = _prepare_audio(file_path, file_extension, is_video)
        start_time = datetime.now()
        if model_type == "parakeet":
            result = transcribe_with_parakeet(
                audio_path, language=language, model_name=model
            )
        else:
            result = transcribe_with_whisper(
                audio_path, language=language, model_size=model, task=task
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
