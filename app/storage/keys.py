"""
Storage key layout.

Everything that belongs to one transcription project lives under
``projects/<id>/`` so a project can be deleted with one prefix delete:

    projects/<id>/source/<filename>
    projects/<id>/subtitles/<name>.srt|.vtt
    projects/<id>/audio/translation_<lang>.wav
    projects/<id>/renders/<name>.mp4|.mkv
    tts/<tts_id>.wav|.mp3
"""

from pathlib import PurePosixPath


def project_prefix(project_id: str) -> str:
    return f"projects/{project_id}/"


def source_key(project_id: str, filename: str) -> str:
    return f"projects/{project_id}/source/{filename}"


def subtitle_key(project_id: str, filename: str) -> str:
    return f"projects/{project_id}/subtitles/{filename}"


def render_key(project_id: str, filename: str) -> str:
    return f"projects/{project_id}/renders/{filename}"


def translation_audio_key(project_id: str, language: str) -> str:
    return f"projects/{project_id}/audio/translation_{language}.wav"


def tts_key(tts_id: str, output_format: str) -> str:
    return f"tts/{tts_id}.{output_format}"


def key_filename(key: str) -> str:
    """Return the last path segment of a key."""
    return PurePosixPath(key).name
