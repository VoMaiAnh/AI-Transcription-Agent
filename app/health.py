"""
Health report for /health (fix for bug C8).

Reports the device actually in use, the models the services really offer, and
one check per dependency, with a short fix for each failed check.
"""

import importlib.util
import shutil
import sys
from typing import Any

from app.config import settings
from app.db import check_db
from app.services import transcription_service, tts_service
from app.storage import get_storage

# What to do when a check fails, shown on the AI Status page.
FIX_HINTS = {
    "database": "Start PostgreSQL (docker compose up -d) and check DATABASE_URL in .env.",
    "storage": "Start Garage (docker compose up -d) and check the S3_* settings in .env.",
    "ffmpeg": "Install FFmpeg and make sure the ffmpeg command is on PATH, then restart the API.",
    "whisper": "Install the speech-to-text backend: pip install -r requirements.txt",
    "parakeet": "Install the Parakeet backend: pip install onnx-asr[cpu,hub]",
    "supertonic": "Install the text-to-speech backend: pip install supertonic",
    "translation": "Install the translation backend: pip install ctranslate2 transformers sentencepiece",
}


def module_available(name: str) -> bool:
    """Return True when a module can be imported, without importing it."""
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def dependency_checks() -> dict[str, bool]:
    """Check every external dependency the app needs. Blocking."""
    return {
        "database": check_db(),
        "storage": get_storage().check(),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "whisper": module_available("whisper"),
        "parakeet": module_available("onnx_asr"),
        "supertonic": module_available("supertonic"),
        "translation": module_available("ctranslate2")
        and module_available("transformers"),
    }


def build_health_report() -> dict[str, Any]:
    """Assemble the /health payload."""
    checks = dependency_checks()
    problems = [
        {"check": name, "fix": FIX_HINTS[name]} for name, ok in checks.items() if not ok
    ]
    return {
        "status": "healthy" if not problems else "degraded",
        "checks": checks,
        "problems": problems,
        "storage_backend": get_storage().name,
        # The device Whisper really runs on, detected with torch. The old
        # report echoed settings.DEVICE, which is always "cpu".
        "device": transcription_service.get_device(),
        "app": {"name": settings.APP_NAME, "version": settings.APP_VERSION},
        "stt": {
            "default_whisper": settings.WHISPER_MODEL,
            "default_parakeet": settings.PARAKEET_MODEL,
            "available_models": [
                model.id for model in transcription_service.get_available_models()
            ],
        },
        "tts": {
            "available_models": [
                model.id for model in tts_service.get_available_models()
            ]
        },
    }
