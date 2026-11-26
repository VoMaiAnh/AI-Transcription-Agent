from pathlib import Path

import pytest

from app.models.transcription import TranscriptionSegment
from app.services.subtitle_service import (
    format_timestamp_srt,
    format_timestamp_vtt,
    generate_srt,
    generate_vtt,
    normalize_subtitle_format,
    save_subtitle,
    write_subtitle_file,
)
from app.storage import get_storage


def test_timestamp_formatting_rounds_to_nearest_millisecond():
    assert format_timestamp_srt(3661.9996) == "01:01:02,000"
    assert format_timestamp_vtt(61.2345) == "00:01:01.234"
    assert format_timestamp_srt(-2.0) == "00:00:00,000"


def test_generate_srt_and_vtt_from_segments():
    segments = [
        TranscriptionSegment(id=0, start=0.0, end=1.5, text=" Hello "),
        TranscriptionSegment(id=1, start=2.0, end=3.25, text="World"),
    ]

    assert generate_srt(segments) == (
        "1\n"
        "00:00:00,000 --> 00:00:01,500\n"
        "Hello\n"
        "\n"
        "2\n"
        "00:00:02,000 --> 00:00:03,250\n"
        "World\n"
    )
    assert generate_vtt(segments).startswith("WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.500")


def test_normalize_subtitle_format_rejects_unknown_format():
    with pytest.raises(ValueError, match="Unsupported subtitle format"):
        normalize_subtitle_format("ass")


def _sample_transcription():
    return {
        "filename": "unsafe name!.mp4",
        "result": {
            "segments": [
                {"id": 0, "start": 0, "end": 1, "text": "Hello there"},
            ],
        },
        "subtitle_paths": {},
    }


def test_save_subtitle_stores_object_and_records_key():
    transcription = _sample_transcription()

    key, filename, content = save_subtitle("abc123", transcription, "srt")

    assert key == "projects/abc123/subtitles/unsafe_name.srt"
    assert filename == "unsafe_name.srt"
    assert content.endswith("Hello there\n")
    assert transcription["subtitle_paths"]["srt"] == key
    assert get_storage().exists(key)


def test_write_subtitle_file_writes_local_copy_for_ffmpeg(tmp_path):
    transcription = _sample_transcription()

    subtitle_path = write_subtitle_file("abc123", transcription, tmp_path, "srt")

    assert subtitle_path == Path(tmp_path) / "unsafe_name.srt"
    assert subtitle_path.read_text(encoding="utf-8").endswith("Hello there\n")
    assert transcription["subtitle_paths"]["srt"] == "projects/abc123/subtitles/unsafe_name.srt"
