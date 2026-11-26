"""
Tests for bug C2: long jobs must not block the event loop, heavy jobs are
limited, and concurrent edits to one record are not lost.
"""

import asyncio
import threading
import time

import httpx
import pytest
from fastapi import FastAPI

from app.concurrency import heavy_job, project_lock
from app.models.transcription import TranscriptionResult, TranscriptionSegment
from app.records import save_transcription, transcription_cache
from app.routers import transcription as transcription_router
from app.services import transcription_service

SLOW_SECONDS = 1.0


@pytest.fixture()
def anyio_backend():
    return "asyncio"


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(transcription_router.router)
    return app


def _slow_whisper(*args, **kwargs) -> TranscriptionResult:
    time.sleep(SLOW_SECONDS)
    return TranscriptionResult(
        text="Hello",
        language="en",
        segments=[TranscriptionSegment(id=0, start=0.0, end=1.0, text="Hello")],
    )


async def _timed(coro):
    response = await coro
    return response, time.perf_counter()


@pytest.mark.anyio
async def test_transcription_does_not_block_other_requests(monkeypatch):
    monkeypatch.setattr(transcription_service, "transcribe_with_whisper", _slow_whisper)
    transport = httpx.ASGITransport(app=_app())

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        started = time.perf_counter()
        slow = asyncio.create_task(
            _timed(
                client.post(
                    "/api/v1/transcribe",
                    files={"file": ("clip.wav", b"RIFF-not-really-audio", "audio/wav")},
                    data={"model": "whisper-base"},
                )
            )
        )
        await asyncio.sleep(0.2)  # let the transcription start
        fast_response, fast_done = await _timed(client.get("/api/v1/list"))
        slow_response, slow_done = await slow

    assert fast_response.status_code == 200
    assert slow_response.status_code == 200, slow_response.text
    # Before the fix the list request waited for the whole transcription.
    assert fast_done - started < SLOW_SECONDS * 0.8
    assert fast_done < slow_done
    assert slow_response.json()["transcription_id"] in transcription_cache


@pytest.mark.anyio
async def test_render_route_does_not_block_other_requests(monkeypatch):
    save_transcription(
        {
            "id": "tx1",
            "filename": "clip.mp4",
            "created_at": "2026-01-01T00:00:00",
            "is_video": True,
            "result": {"text": "", "segments": []},
        }
    )

    def slow_dub(transcription_id, transcription, **kwargs):
        time.sleep(SLOW_SECONDS)
        raise ValueError("stop after the delay")

    monkeypatch.setattr(transcription_router, "create_dubbed_video", slow_dub)
    transport = httpx.ASGITransport(app=_app())

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        started = time.perf_counter()
        slow = asyncio.create_task(client.post("/api/v1/dub/tx1", data={}))
        await asyncio.sleep(0.2)
        fast_response, fast_done = await _timed(client.get("/api/v1/transcription/tx1"))
        slow_response = await slow

    assert fast_response.status_code == 200
    assert fast_done - started < SLOW_SECONDS * 0.8
    assert slow_response.status_code == 400


def test_heavy_jobs_run_one_at_a_time():
    spans: list[tuple[float, float]] = []
    lock = threading.Lock()

    def job():
        with heavy_job():
            start = time.perf_counter()
            time.sleep(0.2)
            with lock:
                spans.append((start, time.perf_counter()))

    threads = [threading.Thread(target=job) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    spans.sort()
    assert len(spans) == 3
    for (_, previous_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start >= previous_end


def test_nested_heavy_job_in_same_thread_does_not_deadlock():
    finished = threading.Event()

    def job():
        with heavy_job():
            with heavy_job():  # e.g. a dub render calling TTS per segment
                finished.set()

    thread = threading.Thread(target=job)
    thread.start()
    thread.join(timeout=2)

    assert finished.is_set()


def test_project_lock_prevents_lost_updates():
    save_transcription(
        {"id": "tx1", "created_at": "2026-01-01T00:00:00", "media_paths": {}}
    )

    def add_media(name: str):
        with project_lock("tx1"):
            record = transcription_cache["tx1"]
            time.sleep(0.1)  # a slow render between read and save
            record["media_paths"][name] = f"projects/tx1/renders/{name}.mp4"
            save_transcription(record)

    threads = [threading.Thread(target=add_media, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert set(transcription_cache["tx1"]["media_paths"]) == {"a", "b"}
