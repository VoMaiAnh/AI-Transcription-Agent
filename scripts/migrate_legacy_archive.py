#!/usr/bin/env python
"""
Copy the old JSON archive (uploads/*.json + files) into the database and
object storage.

    python scripts/migrate_legacy_archive.py [--dry-run] [--force]

- Reads uploads/transcriptions_index.json and uploads/tts_index.json.
- Uploads every file those records point to, using the new key layout.
- Writes the records to the database with storage keys instead of paths.
- Never modifies or deletes anything in uploads/. Delete that folder yourself
  once you have checked the app works with the migrated data.
- Skips records whose id is not a UUID: these are test data written by old
  test runs (bug C9) and phantom TTS entries for translated audio (bug C3).
- Repairs TTS entries the old app rebuilt from bare audio files: reads their
  real duration and sample rate and labels them clearly (C3 fallout).
- Skips records already in the database unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
import wave
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
RECOVERED_MODEL = "Recovered from uploads"
RECOVERED_TEXT = "Recovered TTS audio (the original text was not saved)"
os.chdir(ROOT)  # settings read .env from the working directory
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.db import init_db  # noqa: E402
from app.models.tts import TTSCacheEntry  # noqa: E402
from app.records import transcription_cache, tts_cache  # noqa: E402
from app.storage import get_storage, guess_media_type, keys  # noqa: E402
from app.utils.file_utils import sanitize_filename  # noqa: E402


def is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except (ValueError, TypeError):
        return False


def legacy_file(path_value: Optional[str]) -> Optional[Path]:
    """Resolve a path stored in the old index, relative paths from the repo root."""
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    return path if path.is_file() else None


def strip_id_prefix(name: str, record_id: str) -> str:
    prefix = f"{record_id}_"
    return name[len(prefix):] if name.startswith(prefix) else name


class Migration:
    def __init__(self, dry_run: bool, force: bool) -> None:
        self.dry_run = dry_run
        self.force = force
        self.storage = None if dry_run else get_storage()
        self.stats = {
            "transcriptions_migrated": 0,
            "transcriptions_skipped_existing": 0,
            "transcriptions_skipped_not_uuid": 0,
            "tts_migrated": 0,
            "tts_skipped_existing": 0,
            "tts_skipped_not_uuid": 0,
            "tts_recovered_repaired": 0,
            "files_uploaded": 0,
            "bytes_uploaded": 0,
            "files_missing": 0,
        }
        self.missing: list[str] = []

    def upload(self, path: Path, key: str) -> None:
        self.stats["files_uploaded"] += 1
        self.stats["bytes_uploaded"] += path.stat().st_size
        if self.storage is not None:
            self.storage.put_file(key, path, content_type=guess_media_type(key))

    def note_missing(self, record_id: str, what: str, path_value: Any) -> None:
        self.stats["files_missing"] += 1
        self.missing.append(f"{record_id}: {what} -> {path_value}")

    def migrate_transcription(self, record: dict[str, Any]) -> None:
        record_id = str(record.get("id") or "")
        if not is_uuid(record_id):
            self.stats["transcriptions_skipped_not_uuid"] += 1
            print(f"  skip {record_id!r}: not a UUID (test data)")
            return
        if not self.force and not self.dry_run and record_id in transcription_cache:
            self.stats["transcriptions_skipped_existing"] += 1
            return

        migrated = dict(record)

        source = legacy_file(record.get("source_path"))
        if source:
            filename = sanitize_filename(
                record.get("filename") or strip_id_prefix(source.name, record_id)
            )
            key = keys.source_key(record_id, filename)
            self.upload(source, key)
            migrated["source_path"] = key
        else:
            self.note_missing(record_id, "source", record.get("source_path"))
            migrated["source_path"] = None

        for field, key_for in (
            ("subtitle_paths", keys.subtitle_key),
            ("media_paths", keys.render_key),
        ):
            new_paths: dict[str, str] = {}
            for name, path_value in (record.get(field) or {}).items():
                path = legacy_file(path_value)
                if not path:
                    self.note_missing(record_id, f"{field}[{name}]", path_value)
                    continue
                key = key_for(record_id, strip_id_prefix(path.name, record_id))
                self.upload(path, key)
                new_paths[name] = key
            migrated[field] = new_paths

        translations: dict[str, Any] = {}
        for language, translation in (record.get("translations") or {}).items():
            translation = dict(translation)
            audio_value = translation.get("tts_audio_path")
            if audio_value:
                path = legacy_file(audio_value)
                if path:
                    key = keys.translation_audio_key(record_id, language)
                    self.upload(path, key)
                    translation["tts_audio_path"] = key
                else:
                    self.note_missing(record_id, f"translation audio [{language}]", audio_value)
                    for field in ("tts_audio_path", "tts_duration", "tts_sample_rate"):
                        translation.pop(field, None)
            translations[language] = translation
        migrated["translations"] = translations

        if not self.dry_run:
            transcription_cache[record_id] = migrated
        self.stats["transcriptions_migrated"] += 1
        print(f"  ok   {record_id}  {record.get('filename', '')}")

    def migrate_tts(self, entry: dict[str, Any]) -> None:
        tts_id = str(entry.get("id") or "")
        if not is_uuid(tts_id):
            self.stats["tts_skipped_not_uuid"] += 1
            print(f"  skip {tts_id!r}: not a UUID (phantom entry from bug C3)")
            return
        if not self.force and not self.dry_run and tts_id in tts_cache:
            self.stats["tts_skipped_existing"] += 1
            return

        migrated = dict(entry)
        migrated["file_key"] = None
        for output_format in ("wav", "mp3"):
            path = settings.UPLOAD_DIR / "tts" / f"{tts_id}.{output_format}"
            if path.is_file():
                key = keys.tts_key(tts_id, output_format)
                self.upload(path, key)
                migrated["file_key"] = key
                migrated["output_format"] = output_format
                if repair_recovered_entry(migrated, path):
                    self.stats["tts_recovered_repaired"] += 1
                break
        else:
            self.note_missing(tts_id, "tts audio", f"uploads/tts/{tts_id}.wav|mp3")

        try:
            record = TTSCacheEntry(**migrated)
        except Exception as exc:  # malformed legacy entry
            print(f"  skip {tts_id}: invalid entry ({exc})")
            return
        if not self.dry_run:
            tts_cache[tts_id] = record
        self.stats["tts_migrated"] += 1


def wav_info(path: Path) -> Optional[tuple[float, int]]:
    """Return (duration in seconds, sample rate) of a PCM WAV file, or None."""
    try:
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            return (audio.getnframes() / rate if rate else 0.0), rate
    except (wave.Error, EOFError, OSError):
        return None


def repair_recovered_entry(entry: dict[str, Any], audio_path: Path) -> bool:
    """
    Fill in what the old folder-scan recovery left blank (bug C3 fallout).

    Entries the old app rebuilt from bare audio files have no text, a duration
    of 0 and a sample rate of 0, so they looked broken in Archive. Read the
    real duration and sample rate from the file and say plainly that the text
    was not saved. Returns True when the entry was changed.
    """
    if entry.get("model") != RECOVERED_MODEL:
        return False
    entry["text"] = RECOVERED_TEXT
    info = wav_info(audio_path) if audio_path.suffix.lower() == ".wav" else None
    if info:
        entry["duration"], entry["sample_rate"] = round(info[0], 3), info[1]
    return True


def load_index(name: str) -> list[dict[str, Any]]:
    path = settings.UPLOAD_DIR / name
    if not path.exists():
        print(f"No {path} found, nothing to migrate there.")
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [entry for entry in entries if isinstance(entry, dict)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen; write nothing")
    parser.add_argument("--force", action="store_true", help="Re-copy records that are already migrated")
    args = parser.parse_args()

    print(f"Database: {settings.DATABASE_URL.split('@')[-1]}")
    print(f"Storage:  {settings.STORAGE_BACKEND}")
    print(f"Source:   {settings.UPLOAD_DIR.resolve()}")
    if args.dry_run:
        print("Dry run: nothing will be written.\n")

    migration = Migration(dry_run=args.dry_run, force=args.force)
    if not args.dry_run:
        init_db()
        if not migration.storage.check():  # type: ignore[union-attr]
            print("Storage is not reachable. Run scripts/setup_storage.py first.", file=sys.stderr)
            return 1

    print("\nTranscriptions:")
    for record in load_index("transcriptions_index.json"):
        migration.migrate_transcription(record)

    print("\nTTS history:")
    for entry in load_index("tts_index.json"):
        migration.migrate_tts(entry)

    print("\nSummary:")
    for name, value in migration.stats.items():
        if name == "bytes_uploaded":
            print(f"  {name}: {value / (1024 * 1024):.1f} MB")
        else:
            print(f"  {name}: {value}")
    if migration.missing:
        print("\nFiles referenced by the old index but not found on disk:")
        for line in migration.missing:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
