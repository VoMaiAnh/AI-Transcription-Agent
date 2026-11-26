"""
FastAPI Application Entry Point

AI Transcription & TTS API
- STT: Whisper and Parakeet TDT models for speech-to-text
- TTS: Supertonic 3 for on-device text-to-speech

python -X utf8 -m app.main
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import check_db, init_db
from app.routers import transcription, tts
from app.services.tts_service import get_available_models as get_available_tts_models
from app.storage import get_storage

logger = logging.getLogger("syncra")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Create database tables and check storage before serving requests."""
    await run_in_threadpool(init_db)
    storage = get_storage()
    if not await run_in_threadpool(storage.check):
        logger.warning(
            "Storage backend '%s' is not reachable. Check the Garage container "
            "and the S3_* settings in .env (see docs/IMPROVEMENT_PLAN.md).",
            storage.name,
        )
    yield


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application

    Returns:
        Configured FastAPI application
    """
    # Initialize FastAPI app
    app = FastAPI(
        title=settings.APP_NAME,
        description="""
## Features

### Speech-to-Text (STT)
- **Whisper models**: whisper-tiny, whisper-base, whisper-small, whisper-medium, whisper-large
- **Parakeet TDT models**: parakeet-tdt-0.6b
  - NVIDIA Parakeet TDT 0.6B v3
  - 24+ languages (English, European, Russian, Ukrainian)
  - Precise timestamps ideal for subtitle generation
  - CPU-optimized with ONNX Runtime

### Text-to-Speech (TTS)
- **Supertonic 3**: Supertone/supertonic-3
  - ONNX Runtime local inference
  - 31 supported language codes plus unknown-language fallback
  - Built-in voice styles M1-M5 and F1-F5
  - Speed control for synthesis and first-pass dubbing

### Subtitle Generation
- Generate SRT and VTT subtitle files from transcriptions
- Download subtitles for your audio/video files
- Persist generated subtitle files for replay/download
- Create soft-subtitle MKV outputs or burned-in MP4 outputs with FFmpeg
- Generate first-pass dubbed videos from timestamp-aligned TTS segments
- Dedicated Subtitle Generator tab for precise timestamps
        """,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=settings.CORS_ALLOW_METHODS,
        allow_headers=settings.CORS_ALLOW_HEADERS,
    )

    # Include routers
    app.include_router(transcription.router)
    app.include_router(tts.router)

    # Mount static files for frontend (in production)
    frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
    frontend_assets = frontend_dist / "assets"

    # 1. Mount the CSS/JS compiled assets
    if frontend_assets.exists():
        app.mount("/assets", StaticFiles(directory=str(frontend_assets)), name="assets")

    # 2. FIX: Mount the Logo (and other public folders) explicitly without breaking root routing
    logo_dir = frontend_dist / "Logo"
    if logo_dir.exists():
        app.mount("/Logo", StaticFiles(directory=str(logo_dir)), name="logos")

    @app.get("/", response_class=HTMLResponse, response_model=None)
    async def root(request: Request) -> HTMLResponse | dict[str, str]:
        """
        Root endpoint - serves the frontend application or API info
        """
        # Check if frontend exists
        index_html = Path(__file__).parent.parent / "frontend" / "dist" / "index.html"

        if index_html.exists():
            with open(index_html, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())

        # Return API info if no frontend
        return {
            "name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
        }

    @app.get("/health")
    def health_check() -> dict[str, Any]:
        """Health check endpoint, including database and storage reachability"""
        storage = get_storage()
        checks = {"database": check_db(), "storage": storage.check()}
        return {
            "status": "healthy" if all(checks.values()) else "degraded",
            "checks": checks,
            "storage_backend": storage.name,
            "device": settings.DEVICE,
            "app": {"name": settings.APP_NAME, "version": settings.APP_VERSION},
            "stt": {
                "default_whisper": settings.WHISPER_MODEL,
                "default_parakeet": getattr(
                    settings, "PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v3"
                ),
                "available_models": [
                    "whisper-tiny",
                    "whisper-base",
                    "whisper-small",
                    "whisper-medium",
                    "whisper-large",
                    "parakeet-tdt-0.6b",
                ],
            },
            "tts": {
                "available_models": [model.id for model in get_available_tts_models()]
            },
        }

    return app


# Create application instance
app = create_app()


def main() -> None:
    """Run the application with uvicorn"""
    import uvicorn

    print(f"Starting {settings.APP_NAME}...")
    print(f"Version: {settings.APP_VERSION}")
    print(f"Device: {settings.DEVICE}")
    print("")
    print("STT Models:")
    print(f"  Whisper (default): {settings.WHISPER_MODEL}")
    print(
        f"  Parakeet TDT: {getattr(settings, 'PARAKEET_MODEL', 'nvidia/parakeet-tdt-0.6b-v3')}"
    )
    print("")
    print("TTS Models:")
    for model in get_available_tts_models():
        print(f"  {model.id}")
    print("")
    print(f"Storage backend: {settings.STORAGE_BACKEND}")
    print(f"Database: {settings.DATABASE_URL.split('@')[-1]}")
    print(f"API available at: http://localhost:{settings.PORT}")
    print(f"Docs available at: http://localhost:{settings.PORT}/docs")

    uvicorn.run(
        "app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG
    )


if __name__ == "__main__":
    main()
