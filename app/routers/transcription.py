"""
Transcription Router
Handles audio/video transcription endpoints using Whisper or Parakeet models
"""

import logging
from typing import Any, Optional

from fastapi import (
    APIRouter,
    File,
    UploadFile,
    Form,
    HTTPException,
    Query,
    Request,
)
from fastapi.responses import Response

from app.models.transcription import (
    STTModelsResponse,
    TranslationModelsResponse,
)
from app.concurrency import project_lock
from app.records import (
    delete_transcription_record,
    save_transcription,
    transcription_cache,
)
from app.services.transcription_service import (
    get_available_models,
    process_transcription,
)
from app.services.subtitle_service import (
    ORIGINAL_TRACK,
    get_subtitle_media_type,
    normalize_track_language,
    save_subtitle,
)
from app.services.media_service import (
    FFmpegNotFoundError,
    TranslationNotConfiguredError,
    create_dubbed_subtitled_video,
    create_dubbed_video,
    create_subtitled_video,
    dub_track_name,
)
from app.storage import ObjectNotFoundError, get_storage, guess_media_type, keys
from app.storage.base import content_disposition
from app.services.tts_service import DEFAULT_TTS_MODEL, DEFAULT_TTS_VOICE
from app.services.translation_service import (
    DEFAULT_TRANSLATION_MODEL,
    DEFAULT_TRANSLATION_SOURCE_LANGUAGE,
    DEFAULT_TRANSLATION_TARGET_LANGUAGE,
    TranslationBackendUnavailableError,
    generate_translation_tts_audio,
    get_available_translation_models,
    normalize_translation_language_code,
    translate_transcription,
)


logger = logging.getLogger("syncra")

# Router instance
router = APIRouter(prefix="/api/v1", tags=["transcription"])


def _get_transcription_or_404(transcription_id: str) -> dict[str, Any]:
    """Return a stored transcription record or raise 404."""
    transcription = transcription_cache.get(transcription_id)
    if transcription is None:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return transcription


def _render_failure(exc: Exception) -> HTTPException:
    """
    Turn a render error into an HTTP error without leaking server details.

    Messages written for users (bad input, a missing backend or source file)
    are passed on. FFmpeg output and storage keys only go to the server log.
    """
    if isinstance(exc, (TranslationNotConfiguredError, FFmpegNotFoundError)):
        return HTTPException(status_code=501, detail=str(exc))
    if isinstance(exc, ObjectNotFoundError):
        logger.warning("Render input missing from storage: %s", exc)
        return HTTPException(
            status_code=410,
            detail="A file this project needs is no longer in storage",
        )
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=410, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    logger.error("Render failed", exc_info=exc)
    return HTTPException(
        status_code=500, detail="Rendering failed. See the server log for details."
    )


def _dub_report_headers(transcription: dict[str, Any], track: str) -> dict[str, str]:
    """Counts from the dub's fit report (bug C10), as response headers."""
    report = (transcription.get("dub_reports") or {}).get(track) or {}
    return {
        "X-Dub-Lines-Sped-Up": str(report.get("sped_up", 0)),
        "X-Dub-Lines-Cut": str(report.get("cut", 0)),
    }


def _stored_file_response(
    key: str,
    filename: Optional[str] = None,
    request: Optional[Request] = None,
    headers: Optional[dict[str, str]] = None,
) -> Response:
    """Stream a stored file, honouring byte ranges so media players can seek."""
    name = filename or keys.key_filename(key)
    try:
        return get_storage().response(
            key,
            filename=name,
            media_type=guess_media_type(name),
            range_header=request.headers.get("range") if request else None,
            headers={"Cache-Control": "no-store", **(headers or {})},
        )
    except (ObjectNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=410, detail="Requested media file is no longer available"
        ) from exc


@router.get("/models", response_model=STTModelsResponse)
async def list_stt_models() -> STTModelsResponse:
    """List available STT models"""
    from app.config import settings

    return STTModelsResponse(
        models=get_available_models(),
        default_model="whisper-base",
        default_whisper=settings.WHISPER_MODEL,
        default_parakeet=getattr(
            settings, "PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v3"
        ),
    )


@router.get("/translation/models", response_model=TranslationModelsResponse)
async def list_translation_models() -> TranslationModelsResponse:
    """List available translation models and Live Studio target languages."""
    return TranslationModelsResponse(
        models=get_available_translation_models(),
        default_model=DEFAULT_TRANSLATION_MODEL,
        default_source_language=DEFAULT_TRANSLATION_SOURCE_LANGUAGE,
        default_target_language=DEFAULT_TRANSLATION_TARGET_LANGUAGE,
    )


@router.post("/transcribe")
async def transcribe(
    file: UploadFile = File(..., description="Audio or video file to transcribe"),
    language: Optional[str] = Form(
        None, description="Language code (e.g., 'en', 'zh', 'es')"
    ),
    model: Optional[str] = Form(
        None,
        description="Model: whisper-tiny/base/small/medium/large or parakeet-tdt-0.6b",
    ),
    task: str = Form(
        "transcribe", description="Task: transcribe or translate (Whisper only)"
    ),
) -> dict[str, Any]:
    """
    Transcribe an audio or video file using Whisper or Parakeet TDT models.

    **Supported formats:** MP3, WAV, FLAC, OGG, M4A, AAC, MP4, MOV, MKV, WEBM, AVI

    **Whisper models:** whisper-tiny, whisper-base, whisper-small, whisper-medium, whisper-large
    - General purpose, good for most languages

    **Parakeet TDT models:** parakeet-tdt-0.6b
    - NVIDIA Parakeet TDT 0.6B v3
    - Supports 24+ languages (English, European, Russian, Ukrainian)
    - Precise timestamps, ideal for subtitle generation
    - CPU-optimized with ONNX Runtime
    """
    transcription_id, transcription_data, _ = await process_transcription(
        file=file, language=language, model=model, task=task
    )

    result = transcription_data["result"]

    return {
        "success": True,
        "transcription_id": transcription_id,
        "filename": transcription_data["filename"],
        "language": result.get("language"),
        "text": result.get("text", ""),
        "segments": result.get("segments", []),
        "time_taken": transcription_data["time_taken"],
        "model_used": transcription_data["model_used"],
        "model_type": transcription_data["model_type"],
        "is_video": transcription_data["is_video"],
    }


# Routes below are plain `def` functions: they call the database, object
# storage, models or FFmpeg, which all block. FastAPI runs `def` routes in its
# thread pool, so the event loop stays responsive (bug C2). Routes that change
# a record hold `project_lock` for the whole read-modify-save sequence.


@router.get("/transcription/{transcription_id}")
def get_transcription(transcription_id: str) -> dict[str, Any]:
    """Get transcription result by ID"""
    return _get_transcription_or_404(transcription_id)


@router.get("/transcription/{transcription_id}/source")
def get_transcription_source(transcription_id: str, request: Request) -> Response:
    """Stream the retained source media for a transcription."""
    transcription = _get_transcription_or_404(transcription_id)
    source_key = transcription.get("source_path")
    if not source_key:
        raise HTTPException(
            status_code=404,
            detail="Source media is not available for this transcription",
        )
    return _stored_file_response(source_key, transcription.get("filename"), request)


@router.get("/transcription/{transcription_id}/media/{media_key}")
def get_transcription_media(
    transcription_id: str, media_key: str, request: Request
) -> Response:
    """Stream a rendered media artifact, such as subtitled or dubbed video."""
    transcription = _get_transcription_or_404(transcription_id)
    media_paths = transcription.get("media_paths", {})
    stored_key = media_paths.get(media_key)
    if not stored_key:
        raise HTTPException(
            status_code=404, detail=f"Media artifact '{media_key}' is not available"
        )
    return _stored_file_response(stored_key, request=request)


@router.post("/transcription/{transcription_id}/translate")
def translate_transcription_route(
    transcription_id: str,
    source_language: Optional[str] = Form(None, description="Source language code"),
    target_language: str = Form(..., description="Target language code"),
    model: str = Form(
        DEFAULT_TRANSLATION_MODEL, description="Translation model to use"
    ),
) -> dict[str, Any]:
    """Translate a saved transcription while preserving segment timestamps."""
    with project_lock(transcription_id):
        transcription = _get_transcription_or_404(transcription_id)
        try:
            translation = translate_transcription(
                transcription=transcription,
                source_language=source_language,
                target_language=target_language,
                model_name=model,
            )
            save_transcription(transcription)
        except TranslationBackendUnavailableError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "success": True,
        "transcription_id": transcription_id,
        "translation": translation,
    }


@router.post("/transcription/{transcription_id}/translate/tts")
def generate_translated_tts_route(
    transcription_id: str,
    target_language: str = Form(..., description="Saved translation language code"),
    tts_model: str = Form(DEFAULT_TTS_MODEL, description="TTS model to use"),
    voice: str = Form(DEFAULT_TTS_VOICE, description="Supertonic voice preset"),
    speed: float = Form(1.0, description="Speech speed (0.7-2.0)"),
    replace_existing: bool = Form(
        False, description="Regenerate existing translated audio"
    ),
) -> dict[str, Any]:
    """Generate timestamp-aligned TTS audio for a saved translation."""
    with project_lock(transcription_id):
        transcription = _get_transcription_or_404(transcription_id)
        try:
            translation = generate_translation_tts_audio(
                transcription_id=transcription_id,
                transcription=transcription,
                target_language=target_language,
                tts_model=tts_model,
                voice=voice,
                speed=speed,
                replace_existing=replace_existing,
            )
            save_transcription(transcription)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "success": True,
        "transcription_id": transcription_id,
        "translation": translation,
    }


@router.get("/transcription/{transcription_id}/translation/{language}/audio")
def get_translation_audio(
    transcription_id: str, language: str, request: Request
) -> Response:
    """Stream generated translated TTS audio for a saved translation."""
    transcription = _get_transcription_or_404(transcription_id)

    try:
        target = normalize_translation_language_code(language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    translation = (transcription.get("translations") or {}).get(target)
    if not translation or not translation.get("tts_audio_path"):
        raise HTTPException(status_code=404, detail="Translated audio is not available")

    return _stored_file_response(
        translation["tts_audio_path"],
        f"{transcription_id}_translation_{target}.wav",
        request,
    )


@router.delete("/transcription/{transcription_id}")
def delete_transcription(transcription_id: str) -> dict[str, str]:
    """Delete a transcription and every file stored for it"""
    with project_lock(transcription_id):
        _get_transcription_or_404(transcription_id)
        delete_transcription_record(transcription_id)
    return {"message": "Transcription deleted", "id": transcription_id}


@router.get("/list")
def list_transcriptions() -> dict[str, Any]:
    """List all transcriptions, newest first"""
    transcriptions = transcription_cache.all()
    return {"transcriptions": transcriptions, "total": len(transcriptions)}


@router.get("/subtitle/{transcription_id}")
def get_subtitle(
    transcription_id: str,
    format: str = Query("srt", description="Subtitle format: srt or vtt"),
    language: str = Query("original", description="Subtitle track language"),
) -> Response:
    """
    Download subtitle file for a transcription

    The generated file is also saved to storage and recorded on the
    transcription.

    Args:
        transcription_id: ID of the transcription
        format: Subtitle format (srt or vtt)
        language: Subtitle track language, or original
    """
    with project_lock(transcription_id):
        transcription = _get_transcription_or_404(transcription_id)
        try:
            _key, filename, content = save_subtitle(
                transcription_id,
                transcription,
                format,
                language=language,
            )
            save_transcription(transcription)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=content.encode("utf-8"),
        media_type=get_subtitle_media_type(format),
        headers={
            "Content-Disposition": content_disposition(filename),
            "X-Transcription-ID": transcription_id,
            "X-Track-Language": normalize_track_language(language),
        },
    )


@router.post("/subtitle/{transcription_id}")
def post_subtitle(
    transcription_id: str,
    format: str = Form("srt", description="Subtitle format: srt or vtt"),
    language: str = Form("original", description="Subtitle track language"),
) -> Response:
    """Backward-compatible subtitle download endpoint for older clients."""
    return get_subtitle(
        transcription_id=transcription_id,
        format=format,
        language=language,
    )


@router.post("/subtitle/{transcription_id}/embed")
def embed_subtitle_in_video(
    transcription_id: str,
    mode: str = Form("soft", description="Subtitle mode: soft or hard"),
    format: str = Form("srt", description="Subtitle format: srt or vtt"),
    language: str = Form("original", description="Subtitle track language"),
) -> Response:
    """
    Generate a video with subtitles embedded.

    Soft mode muxes a selectable subtitle stream into an MKV.
    Hard mode burns subtitles into the picture and returns an MP4.
    """
    with project_lock(transcription_id):
        transcription = _get_transcription_or_404(transcription_id)
        try:
            kwargs: dict[str, Any] = {
                "transcription_id": transcription_id,
                "transcription": transcription,
                "mode": mode,
                "format": format,
            }
            if normalize_track_language(language) != ORIGINAL_TRACK:
                kwargs["language"] = language
            output_key = create_subtitled_video(**kwargs)
            save_transcription(transcription)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _render_failure(exc) from exc

    return _stored_file_response(
        output_key,
        headers={
            "X-Transcription-ID": transcription_id,
            "X-Subtitle-Mode": mode,
            "X-Track-Language": normalize_track_language(language),
        },
    )


@router.post("/dub/{transcription_id}")
def dub_video(
    transcription_id: str,
    language: Optional[str] = Form(
        None, description="Saved track language, or original"
    ),
    target_language: Optional[str] = Form(
        None,
        description="Legacy optional target language. Use 'en' for Whisper translation.",
    ),
    tts_model: str = Form(DEFAULT_TTS_MODEL, description="TTS model to use"),
    voice: str = Form(
        DEFAULT_TTS_VOICE, description="Supertonic voice preset: M1-M5 or F1-F5"
    ),
    speed: float = Form(1.0, description="Speech speed (0.7-2.0)"),
    pitch: float = Form(
        1.0, description="Voice pitch shift, 0.5 (octave down) to 2.0 (octave up)"
    ),
    original_volume: float = Form(
        0.15,
        description="Original audio bed volume from 0.0 to 1.0. Use 0.0 to replace original audio with the dub.",
    ),
    whisper_model: str = Form(
        "whisper-base", description="Whisper model for optional English translation"
    ),
) -> Response:
    """
    Generate a dubbed video by synthesizing timestamp-aligned speech per segment.
    """
    if original_volume < 0 or original_volume > 1:
        raise HTTPException(
            status_code=400, detail="original_volume must be between 0.0 and 1.0"
        )

    with project_lock(transcription_id):
        transcription = _get_transcription_or_404(transcription_id)
        try:
            output_key = create_dubbed_video(
                transcription_id=transcription_id,
                transcription=transcription,
                language=language,
                target_language=target_language,
                tts_model=tts_model,
                voice=voice,
                speed=speed,
                pitch=pitch,
                original_volume=original_volume,
                whisper_model=whisper_model,
            )
            save_transcription(transcription)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _render_failure(exc) from exc

    return _stored_file_response(
        output_key,
        headers={
            "X-Transcription-ID": transcription_id,
            "X-Track-Language": normalize_track_language(language),
            **_dub_report_headers(
                transcription, dub_track_name(language, target_language)
            ),
        },
    )


@router.post("/dub/{transcription_id}/subtitle")
def dub_and_subtitle_video(
    transcription_id: str,
    language: Optional[str] = Form(
        None, description="Saved track language, or original"
    ),
    subtitle_mode: str = Form("hard", description="Subtitle mode: soft or hard"),
    subtitle_format: str = Form("srt", description="Subtitle format: srt or vtt"),
    target_language: Optional[str] = Form(
        None,
        description="Legacy optional target language. Use 'en' for Whisper translation.",
    ),
    tts_model: str = Form(DEFAULT_TTS_MODEL, description="TTS model to use"),
    voice: str = Form(
        DEFAULT_TTS_VOICE, description="Supertonic voice preset: M1-M5 or F1-F5"
    ),
    speed: float = Form(1.0, description="Speech speed (0.7-2.0)"),
    pitch: float = Form(
        1.0, description="Voice pitch shift, 0.5 (octave down) to 2.0 (octave up)"
    ),
    original_volume: float = Form(
        0.15,
        description="Original audio bed volume from 0.0 to 1.0. Use 0.0 to replace original audio with the dub.",
    ),
    whisper_model: str = Form(
        "whisper-base", description="Whisper model for optional English translation"
    ),
) -> Response:
    """Generate one final video containing both dubbing and subtitles."""
    if original_volume < 0 or original_volume > 1:
        raise HTTPException(
            status_code=400, detail="original_volume must be between 0.0 and 1.0"
        )

    with project_lock(transcription_id):
        transcription = _get_transcription_or_404(transcription_id)
        try:
            output_key = create_dubbed_subtitled_video(
                transcription_id=transcription_id,
                transcription=transcription,
                language=language,
                subtitle_mode=subtitle_mode,
                subtitle_format=subtitle_format,
                target_language=target_language,
                tts_model=tts_model,
                voice=voice,
                speed=speed,
                pitch=pitch,
                original_volume=original_volume,
                whisper_model=whisper_model,
            )
            save_transcription(transcription)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _render_failure(exc) from exc

    return _stored_file_response(
        output_key,
        headers={
            "X-Transcription-ID": transcription_id,
            "X-Track-Language": normalize_track_language(language),
            "X-Subtitle-Mode": subtitle_mode,
            # The combined render always dubs the normalized track.
            **_dub_report_headers(transcription, normalize_track_language(language)),
        },
    )
