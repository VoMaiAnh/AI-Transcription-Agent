"""
Media output service for subtitle embedding and dubbed video generation.

Every render runs in a scratch folder: inputs are downloaded from object
storage, FFmpeg writes its output there, and the result is uploaded back.
Functions return the storage key of the rendered file.
"""

import io
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional, cast

import numpy as np
import scipy.io.wavfile as wavfile
from pydub import AudioSegment, effects

from app.models.transcription import TranscriptionSegment
from app.services.subtitle_service import (
    ORIGINAL_TRACK,
    get_segments_from_transcription,
    normalize_subtitle_format,
    normalize_track_language,
    write_subtitle_file,
)
from app.services.tts_service import (
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    synthesize_audio,
)
from app.concurrency import heavy_job
from app.storage import ObjectNotFoundError, get_storage, keys
from app.storage.workspace import workspace


class TranslationNotConfiguredError(RuntimeError):
    """Raised when a requested translation target is not available."""


def get_video_media_type(path: Path) -> str:
    """Return an appropriate media type for a generated video file."""
    if path.suffix.lower() == ".mkv":
        return "video/x-matroska"
    return "video/mp4"


def ensure_ffmpeg_available() -> None:
    """Raise a helpful error if FFmpeg is unavailable."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or is not available on PATH")


@heavy_job()
def _run_ffmpeg(args: list[str]) -> None:
    """Run FFmpeg and turn stderr into a concise Python exception."""
    ensure_ffmpeg_available()
    completed = subprocess.run(
        ["ffmpeg", "-y", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()
        message = detail[-1] if detail else "Unknown FFmpeg error"
        raise RuntimeError(f"FFmpeg failed: {message}")


def _fetch_video_source(transcription: dict[str, Any], work: Path) -> Path:
    """Download the stored source video for a transcription into ``work``."""
    if not transcription.get("is_video"):
        raise ValueError(
            "Subtitle embedding and dubbing require an uploaded video source"
        )

    source_key = str(transcription.get("source_path") or "")
    if not source_key:
        raise FileNotFoundError(
            "Original video source is no longer available for this transcription"
        )
    try:
        return get_storage().download(source_key, work / keys.key_filename(source_key))
    except ObjectNotFoundError as exc:
        raise FileNotFoundError(
            "Original video source is no longer available for this transcription"
        ) from exc


def _store_render(
    transcription_id: str,
    transcription: dict[str, Any],
    output_path: Path,
    cache_key: str,
) -> str:
    """Upload a rendered file and record its key on the transcription."""
    key = keys.render_key(transcription_id, output_path.name)
    get_storage().put_file(
        key, output_path, content_type=get_video_media_type(output_path)
    )
    media_paths = cast(dict[str, str], transcription.setdefault("media_paths", {}))
    media_paths[cache_key] = key
    return key


def _escape_subtitle_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's subtitles video filter."""
    normalized = path.resolve().as_posix()
    normalized = normalized.replace("\\", "/")
    normalized = normalized.replace(":", r"\:")
    normalized = normalized.replace("'", r"\'")
    return normalized


def _soft_subtitle_args(
    video_path: Path, subtitle_path: Path, format_lower: str, output_path: Path
) -> list[str]:
    """FFmpeg arguments to mux a selectable subtitle stream into an MKV."""
    subtitle_codec = "srt" if format_lower == "srt" else "webvtt"
    return [
        "-i",
        str(video_path),
        "-i",
        str(subtitle_path),
        "-map",
        "0",
        "-map",
        "1:0",
        "-c",
        "copy",
        "-c:s",
        subtitle_codec,
        str(output_path),
    ]


def _hard_subtitle_args(
    video_path: Path, subtitle_path: Path, output_path: Path, crf: str
) -> list[str]:
    """FFmpeg arguments to burn subtitles into the picture."""
    escaped_subtitle_path = _escape_subtitle_filter_path(subtitle_path)
    return [
        "-i",
        str(video_path),
        "-vf",
        f"subtitles='{escaped_subtitle_path}'",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        crf,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(output_path),
    ]


@heavy_job()
def create_subtitled_video(
    transcription_id: str,
    transcription: dict[str, Any],
    mode: str = "soft",
    format: str = "srt",
    language: Optional[str] = None,
) -> str:
    """
    Create a video with generated subtitles embedded.

    Args:
        transcription_id: Transcription ID
        transcription: Transcription record (the caller saves it afterwards)
        mode: "soft" to mux a subtitle stream, "hard" to burn captions into video
        format: Subtitle format to generate
        language: Optional subtitle track language, or original

    Returns:
        Storage key of the generated video
    """
    mode_lower = (mode or "soft").lower().strip()
    if mode_lower not in {"soft", "hard"}:
        raise ValueError("Subtitle embed mode must be 'soft' or 'hard'")

    format_lower = normalize_subtitle_format(format)
    track = normalize_track_language(language)
    cache_key = (
        f"subtitles_{mode_lower}_{format_lower}"
        if track == ORIGINAL_TRACK
        else f"subtitles_{track}_{mode_lower}_{format_lower}"
    )

    with workspace("subtitle-") as work:
        source_path = _fetch_video_source(transcription, work)
        subtitle_path = write_subtitle_file(
            transcription_id, transcription, work, format_lower, language=track
        )

        if mode_lower == "soft":
            output_name = (
                f"subtitles_{format_lower}.mkv"
                if track == ORIGINAL_TRACK
                else f"subtitles_{track}_{format_lower}.mkv"
            )
            output_path = work / "out" / output_name
            output_path.parent.mkdir()
            args = _soft_subtitle_args(
                source_path, subtitle_path, format_lower, output_path
            )
        else:
            output_name = (
                "subtitles_burned.mp4"
                if track == ORIGINAL_TRACK
                else f"subtitles_{track}_burned.mp4"
            )
            output_path = work / "out" / output_name
            output_path.parent.mkdir()
            args = _hard_subtitle_args(
                source_path, subtitle_path, output_path, crf="23"
            )

        _run_ffmpeg(args)
        return _store_render(transcription_id, transcription, output_path, cache_key)


def _audio_array_to_segment(audio_data: np.ndarray, sample_rate: int) -> AudioSegment:
    """Convert float audio samples into a pydub segment."""
    if audio_data.size == 0:
        return AudioSegment.silent(duration=0)

    clipped = np.clip(audio_data, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)

    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, pcm)
    buffer.seek(0)
    return AudioSegment.from_file(buffer, format="wav")


def _fit_audio_to_duration(audio: AudioSegment, target_ms: int) -> AudioSegment:
    """Fit synthesized audio into a segment's timestamp window."""
    if target_ms <= 0:
        return AudioSegment.silent(duration=0)

    if len(audio) == 0:
        return AudioSegment.silent(duration=target_ms)

    if len(audio) > target_ms + 20:
        playback_speed = len(audio) / target_ms
        if 1.0 < playback_speed <= 2.0 and target_ms >= 150:
            try:
                audio = effects.speedup(
                    audio,
                    playback_speed=playback_speed,
                    chunk_size=50,
                    crossfade=10,
                )
            except Exception:
                pass
        audio = audio[:target_ms]

    if len(audio) < target_ms:
        audio += AudioSegment.silent(duration=target_ms - len(audio))

    return audio


def _with_volume(audio: AudioSegment, volume: float) -> AudioSegment:
    """Scale an audio segment by a 0.0-1.0 volume factor."""
    if volume <= 0:
        return AudioSegment.silent(duration=len(audio))
    if volume >= 1:
        return audio
    return audio + (20 * math.log10(volume))


def _segments_for_render_track(
    source_path: Path,
    transcription: dict[str, Any],
    language: Optional[str],
    target_language: Optional[str],
    whisper_model: str,
) -> list[TranscriptionSegment]:
    """
    Return original, saved translated, or legacy Whisper-English segments.

    The new workflow passes ``language`` and expects a saved translation. If old
    clients only pass ``target_language=en``, keep the previous Whisper fallback.
    """
    source_language = (transcription.get("result", {}).get("language") or "").lower()
    if language is not None:
        track = normalize_track_language(language)
        if track == ORIGINAL_TRACK:
            return get_segments_from_transcription(transcription)
        try:
            return get_segments_from_transcription(transcription, track)
        except ValueError as exc:
            raise TranslationNotConfiguredError(str(exc)) from exc

    target = (target_language or "").lower().strip()
    if not target or target in {"original", source_language}:
        return get_segments_from_transcription(transcription)

    if target != "en":
        raise TranslationNotConfiguredError(
            "Translation is currently only available for target_language='en'"
        )

    from app.services.transcription_service import transcribe_with_whisper

    translated = transcribe_with_whisper(
        str(source_path),
        language=source_language or None,
        model_size=whisper_model,
        task="translate",
    )
    return translated.segments


def _fetch_saved_translation_audio(
    transcription: dict[str, Any],
    language: Optional[str],
    work: Path,
) -> Optional[Path]:
    """Download saved translated audio if the selected track has one."""
    track = normalize_track_language(language)
    if track == ORIGINAL_TRACK:
        return None
    translation = (transcription.get("translations") or {}).get(track)
    if not translation or not translation.get("tts_audio_path"):
        return None
    audio_key = str(translation["tts_audio_path"])
    try:
        return get_storage().download(audio_key, work / keys.key_filename(audio_key))
    except ObjectNotFoundError:
        return None


def _render_dubbed_video(
    transcription: dict[str, Any],
    work: Path,
    language: Optional[str],
    target_language: Optional[str],
    tts_model: str,
    voice: str,
    speed: float,
    pitch: float,
    original_volume: float,
    whisper_model: str,
) -> tuple[Path, str]:
    """Render a dubbed MP4 inside ``work``. Returns (output path, track name)."""
    source_path = _fetch_video_source(transcription, work)
    segments = _segments_for_render_track(
        source_path,
        transcription,
        language,
        target_language,
        whisper_model,
    )

    if not segments:
        raise ValueError("No timed segments available for dubbing")

    if language is not None:
        target = normalize_track_language(language)
    else:
        target = (target_language or ORIGINAL_TRACK).lower().strip()
    if not target:
        target = ORIGINAL_TRACK

    output_dir = work / "out"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"dubbed_{target}.mp4"
    audio_path = work / f"dubbed_{target}.wav"

    try:
        source_audio = AudioSegment.from_file(source_path)
        base_duration_ms = max(
            len(source_audio),
            int(max(segment.end for segment in segments) * 1000),
        )
    except Exception:
        source_audio = AudioSegment.silent(duration=0)
        base_duration_ms = int(max(segment.end for segment in segments) * 1000)

    saved_audio_path = _fetch_saved_translation_audio(transcription, language, work)
    if saved_audio_path:
        dubbed_track = AudioSegment.from_file(saved_audio_path)
        if len(dubbed_track) < base_duration_ms:
            dubbed_track += AudioSegment.silent(
                duration=base_duration_ms - len(dubbed_track)
            )
        elif len(dubbed_track) > base_duration_ms:
            base_duration_ms = len(dubbed_track)
    else:
        dubbed_track = AudioSegment.silent(duration=base_duration_ms)
        tts_language = (
            target
            if target != ORIGINAL_TRACK
            else transcription.get("result", {}).get("language")
        )

        for segment in segments:
            target_ms = max(0, int((segment.end - segment.start) * 1000))
            if target_ms == 0:
                continue

            audio_data, sample_rate, _duration = synthesize_audio(
                text=segment.text.strip(),
                model_name=tts_model,
                voice=voice,
                speed=speed,
                pitch=pitch,
                language=tts_language,
            )
            spoken_segment = _audio_array_to_segment(audio_data, sample_rate)
            spoken_segment = _fit_audio_to_duration(spoken_segment, target_ms)
            dubbed_track = dubbed_track.overlay(
                spoken_segment, position=int(segment.start * 1000)
            )

    if original_volume > 0 and len(source_audio) > 0:
        source_bed = source_audio[:base_duration_ms]
        if len(source_bed) < base_duration_ms:
            source_bed += AudioSegment.silent(
                duration=base_duration_ms - len(source_bed)
            )
        mixed_audio = _with_volume(source_bed, min(original_volume, 1.0)).overlay(
            dubbed_track
        )
    else:
        mixed_audio = dubbed_track

    mixed_audio.export(audio_path, format="wav")

    _run_ffmpeg(
        [
            "-i",
            str(source_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ]
    )
    return output_path, target


@heavy_job()
def create_dubbed_video(
    transcription_id: str,
    transcription: dict[str, Any],
    language: Optional[str] = None,
    target_language: Optional[str] = None,
    tts_model: str = DEFAULT_TTS_MODEL,
    voice: str = DEFAULT_TTS_VOICE,
    speed: float = 1.0,
    pitch: float = 1.0,
    original_volume: float = 0.15,
    whisper_model: str = "whisper-base",
) -> str:
    """
    Generate a dubbed video from timestamped transcription segments.

    Args:
        transcription_id: Transcription ID
        transcription: Transcription record (the caller saves it afterwards)
        language: Optional saved transcript track language, or original.
        target_language: Legacy optional target language. "en" uses Whisper translate.
        tts_model: TTS model to use per segment
        voice: TTS voice
        speed: TTS speed
        pitch: TTS pitch
        original_volume: Background volume for the original audio, 0.0-1.0
        whisper_model: Whisper model for optional English translation

    Returns:
        Storage key of the generated dubbed video
    """
    with workspace("dub-") as work:
        output_path, target = _render_dubbed_video(
            transcription,
            work,
            language=language,
            target_language=target_language,
            tts_model=tts_model,
            voice=voice,
            speed=speed,
            pitch=pitch,
            original_volume=original_volume,
            whisper_model=whisper_model,
        )
        return _store_render(
            transcription_id, transcription, output_path, f"dubbed_{target}"
        )


@heavy_job()
def create_dubbed_subtitled_video(
    transcription_id: str,
    transcription: dict[str, Any],
    language: Optional[str] = None,
    subtitle_mode: str = "hard",
    subtitle_format: str = "srt",
    target_language: Optional[str] = None,
    tts_model: str = DEFAULT_TTS_MODEL,
    voice: str = DEFAULT_TTS_VOICE,
    speed: float = 1.0,
    pitch: float = 1.0,
    original_volume: float = 0.15,
    whisper_model: str = "whisper-base",
) -> str:
    """
    Create one final video containing both the selected dub and subtitle track.

    The intermediate dubbed video is stored too, as before.

    Returns:
        Storage key of the combined video
    """
    mode_lower = (subtitle_mode or "hard").lower().strip()
    if mode_lower not in {"soft", "hard"}:
        raise ValueError("Subtitle mode must be 'soft' or 'hard'")

    format_lower = normalize_subtitle_format(subtitle_format)
    track = normalize_track_language(language)

    with workspace("dub-subtitle-") as work:
        dubbed_path, target = _render_dubbed_video(
            transcription,
            work,
            language=track,
            target_language=target_language,
            tts_model=tts_model,
            voice=voice,
            speed=speed,
            pitch=pitch,
            original_volume=original_volume,
            whisper_model=whisper_model,
        )
        _store_render(transcription_id, transcription, dubbed_path, f"dubbed_{target}")

        subtitle_path = write_subtitle_file(
            transcription_id, transcription, work, format_lower, language=track
        )

        if mode_lower == "soft":
            output_path = work / "out" / f"dubbed_{track}_subtitles_{format_lower}.mkv"
            args = _soft_subtitle_args(
                dubbed_path, subtitle_path, format_lower, output_path
            )
        else:
            output_path = work / "out" / f"dubbed_{track}_burned.mp4"
            args = _hard_subtitle_args(
                dubbed_path, subtitle_path, output_path, crf="20"
            )

        _run_ffmpeg(args)
        return _store_render(
            transcription_id,
            transcription,
            output_path,
            f"combined_{track}_{mode_lower}_{format_lower}",
        )
