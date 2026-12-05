"""
FastAPI Application Entry Point

AI Transcription & TTS API
- STT: Whisper and Parakeet TDT models for speech-to-text
- TTS: Supertonic 3 for on-device text-to-speech

python -X utf8 -m app.main
"""

import logging
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import init_db
from app.health import build_health_report
from app.routers import transcription, tts
from app.services.transcription_service import get_device
from app.services.tts_service import get_available_models as get_available_tts_models
from app.storage import get_storage

logger = logging.getLogger("syncra")

DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

# Addresses that only accept connections from this computer.
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Paths the frontend fallback must never answer with index.html.
RESERVED_PREFIXES = ("api/", "assets/", "docs/", "redoc/")
RESERVED_PATHS = {"api", "health", "docs", "redoc", "openapi.json"}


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
    # Importing torch to find the device takes seconds. Do it in the background
    # so the server answers at once and /health has the device soon after.
    threading.Thread(target=_report_device, name="detect-device", daemon=True).start()
    yield


def _report_device() -> None:
    """Detect the inference device and print it under the startup banner."""
    # One write, so the line cannot interleave with uvicorn's log output.
    sys.stdout.write(f"Device: {get_device()}\n")
    sys.stdout.flush()


def create_app(frontend_dist: Optional[Path] = None) -> FastAPI:
    """
    Create and configure FastAPI application

    Args:
        frontend_dist: Folder with the built frontend. Defaults to
            frontend/dist; tests pass a temporary folder.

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
  - NVIDIA Parakeet TDT 0.6B v3, run with ONNX Runtime (onnx-asr)
  - 25 European languages, detected automatically
  - Word-level timestamps, split into subtitle-sized lines
  - int8 model by default (about 670 MB, downloaded on first use)

### Text-to-Speech (TTS)
- **Supertonic 3**: Supertone/supertonic-3
  - ONNX Runtime local inference
  - 31 supported language codes plus unknown-language fallback
  - Built-in voice styles M1-M5 and F1-F5
  - Speed and pitch control for synthesis and first-pass dubbing

### Subtitle Generation
- Generate SRT and VTT subtitle files from transcriptions
- Download subtitles for your audio/video files
- Persist generated subtitle files for replay/download
- Create soft-subtitle MKV outputs or burned-in MP4 outputs with FFmpeg
- Generate first-pass dubbed videos from timestamp-aligned TTS segments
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

    # Built frontend (production). Hashed JS/CSS bundles get a static mount;
    # everything else in the build is served by the fallback route at the end.
    dist = (frontend_dist or DEFAULT_FRONTEND_DIST).resolve()
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(dist / "assets")), name="assets")

    @app.get("/health")
    def health_check() -> dict[str, Any]:
        """
        Health check: detected device, available models, and one check per
        dependency (database, storage, FFmpeg, Whisper, Supertonic, translation).
        Always answers 200; "status" is "degraded" when any check fails.
        """
        return build_health_report()

    # Must stay the last route: it matches every GET path not handled above.
    @app.api_route(
        "/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False
    )
    def frontend(full_path: str) -> Response:
        """
        Serve the single-page app so deep links work on refresh (bug C7).

        Real files from the build (vite.svg, Logo/...) are returned as files.
        Any other page path, such as /editor/<id> or /studio/<id>, gets
        index.html and the React router takes over in the browser. API paths,
        docs paths and missing files keep returning 404.
        """
        index_html = dist / "index.html"
        if not index_html.is_file():
            if full_path == "":
                return JSONResponse(_api_info())
            raise HTTPException(status_code=404, detail="Not Found")

        if full_path.startswith(RESERVED_PREFIXES) or full_path in RESERVED_PATHS:
            raise HTTPException(status_code=404, detail="Not Found")

        candidate = (dist / full_path).resolve()
        if not candidate.is_relative_to(dist):
            # "..", absolute or drive paths that would leave the build folder.
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path and candidate.is_file():
            return FileResponse(candidate)

        # A path that looks like a file (has an extension) is a missing asset,
        # not a page: answering with index.html would hide the real error.
        if "." in PurePosixPath(full_path).name:
            raise HTTPException(status_code=404, detail="Not Found")

        # No caching, so a new build is picked up on the next page load.
        return FileResponse(index_html, headers={"Cache-Control": "no-cache"})

    return app


def _api_info() -> dict[str, str]:
    """What "/" returns when no frontend build is present."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
    }


# Create application instance
app = create_app()


def network_exposure_warning(host: str) -> Optional[str]:
    """
    A warning when the server is reachable from other machines, else None.

    The API has no login, so anyone who can reach it can read and delete the
    whole archive.
    """
    if host in LOOPBACK_HOSTS or host.startswith("127."):
        return None
    return (
        f"WARNING: listening on {host}, so other devices on your network can "
        "reach this server. The API has no login: anyone who can reach it can "
        "read and delete your archive. Set HOST=127.0.0.1 in .env unless you "
        "need network access."
    )


def main() -> None:
    """Run the application with uvicorn"""
    import uvicorn

    print(f"Starting {settings.APP_NAME}...")
    print(f"Version: {settings.APP_VERSION}")
    print("")
    print("STT Models:")
    print(f"  Whisper (default): {settings.WHISPER_MODEL}")
    print(f"  Parakeet TDT: {settings.PARAKEET_MODEL}")
    print("")
    print("TTS Models:")
    for model in get_available_tts_models():
        print(f"  {model.id}")
    print("")
    print(f"Storage backend: {settings.STORAGE_BACKEND}")
    print(f"Database: {settings.DATABASE_URL.split('@')[-1]}")
    print(f"API available at: http://localhost:{settings.PORT}")
    print(f"Docs available at: http://localhost:{settings.PORT}/docs")
    warning = network_exposure_warning(settings.HOST)
    if warning:
        print("")
        print(warning)

    uvicorn.run(
        "app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG
    )


if __name__ == "__main__":
    main()
