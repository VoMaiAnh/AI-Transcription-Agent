"""
Application configuration using pydantic-settings
"""

import tempfile
from pathlib import Path
from typing import Literal, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    # Application settings
    APP_NAME: str = "AI Transcription & TTS API"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False

    # Server settings. The API has no login, so by default it only accepts
    # connections from this computer. Set HOST=0.0.0.0 in .env to open it to
    # your network, and only on a network you trust.
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    # STT Model settings
    STT_MODEL: str = "base"
    WHISPER_MODEL: str = "base"
    PARAKEET_MODEL: str = "nvidia/parakeet-tdt-0.6b-v3"
    # "int8" downloads about 670 MB and runs faster on CPU; "" uses the full
    # precision model (about 2.5 GB).
    PARAKEET_QUANTIZATION: Optional[str] = "int8"

    # TTS Model settings
    TTS_MODEL: str = "Supertone/supertonic-3"

    # Translation Model settings
    TRANSLATION_MODEL: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8"

    # Device settings
    # Not used to pick the device: Whisper uses CUDA when torch detects it.
    # /health reports the detected device (bug C8).
    DEVICE: str = "cpu"

    # File settings
    MAX_FILE_SIZE: int = 52428800  # 50MB in bytes
    # Legacy folder for the pre-database archive. Only the migration script and
    # the "local" storage backend default read from it now.
    UPLOAD_DIR: Path = Path("./uploads")

    # Database (archive records). PostgreSQL in normal use; any SQLAlchemy URL
    # works, e.g. "sqlite:///./uploads/syncra.db" for a quick local run.
    DATABASE_URL: str = "postgresql+psycopg://syncra:syncra@localhost:5432/syncra"

    # Object storage (media files). "s3" targets Garage or any S3-compatible
    # service; "local" keeps files in LOCAL_STORAGE_DIR (tests, offline dev).
    STORAGE_BACKEND: Literal["s3", "local"] = "s3"
    S3_ENDPOINT_URL: Optional[str] = "http://localhost:3900"
    S3_REGION: str = "garage"
    S3_BUCKET: str = "syncra"
    S3_ACCESS_KEY_ID: str = ""
    S3_SECRET_ACCESS_KEY: str = ""
    LOCAL_STORAGE_DIR: Optional[Path] = None

    # Scratch space for FFmpeg/Whisper while a job runs. Every job gets its own
    # temporary folder that is deleted when the job ends; nothing permanent
    # lives here.
    WORK_DIR: Optional[Path] = None

    # How many CPU-heavy jobs (transcription, translation, TTS, FFmpeg renders)
    # may run at the same time. Others wait their turn. Raise it only on
    # machines with enough cores, RAM or GPU memory.
    MAX_CONCURRENT_JOBS: int = 1

    # CORS settings. The Vite dev server proxies /api and the built app is
    # served by FastAPI itself, so the browser normally makes same-origin
    # requests and needs no CORS at all. Only list other front-end origins
    # here, as JSON in .env: CORS_ORIGINS=["https://studio.example.com"].
    # A "*" origin together with credentials is invalid per the CORS spec.
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    CORS_ALLOW_CREDENTIALS: bool = False
    CORS_ALLOW_METHODS: list[str] = ["*"]
    CORS_ALLOW_HEADERS: list[str] = ["*"]

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug_flag(cls, value: object) -> object:
        """Accept common deployment words for DEBUG in addition to booleans."""
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"release", "prod", "production", "false", "0", "no"}:
                return False
            if normalized in {"debug", "dev", "development", "true", "1", "yes"}:
                return True
        return value

    @property
    def upload_dir(self) -> Path:
        """Get the legacy upload directory, creating it if it doesn't exist."""
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return self.UPLOAD_DIR

    @property
    def local_storage_dir(self) -> Path:
        """Root folder for the "local" storage backend."""
        root = self.LOCAL_STORAGE_DIR or (self.UPLOAD_DIR / "storage")
        root.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def work_dir(self) -> Path:
        """Root folder for per-job scratch directories."""
        root = self.WORK_DIR or (Path(tempfile.gettempdir()) / "syncra-work")
        root.mkdir(parents=True, exist_ok=True)
        return root


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get settings instance"""
    return settings
