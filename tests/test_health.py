"""
Tests for bug C8: /health reported the configured device instead of the
detected one, hard-coded its model list, and never checked FFmpeg or the
installed AI backends.
"""

import pytest
from fastapi.testclient import TestClient

from app import health
from app.config import settings
from app.main import create_app
from app.services import transcription_service, tts_service

ALL_CHECKS = {
    "database",
    "storage",
    "ffmpeg",
    "whisper",
    "parakeet",
    "supertonic",
    "translation",
}


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(frontend_dist=tmp_path / "no-build"))


@pytest.fixture()
def everything_installed(monkeypatch):
    monkeypatch.setattr(health.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(health, "module_available", lambda name: True)


def test_healthy_when_every_dependency_is_present(client, everything_installed):
    report = client.get("/health").json()

    assert report["status"] == "healthy"
    assert set(report["checks"]) == ALL_CHECKS
    assert all(report["checks"].values())
    assert report["problems"] == []
    assert report["storage_backend"] == "local"


def test_reports_the_detected_device_not_the_setting(client, everything_installed, monkeypatch):
    monkeypatch.setattr(settings, "DEVICE", "cpu")
    monkeypatch.setattr(transcription_service, "get_device", lambda: "cuda")

    assert client.get("/health").json()["device"] == "cuda"


def test_model_lists_come_from_the_services(client, everything_installed):
    report = client.get("/health").json()

    assert report["stt"]["available_models"] == [
        model.id for model in transcription_service.get_available_models()
    ]
    assert report["tts"]["available_models"] == [
        model.id for model in tts_service.get_available_models()
    ]
    assert report["stt"]["default_parakeet"] == settings.PARAKEET_MODEL


def test_missing_ffmpeg_makes_the_report_degraded_with_a_fix(client, monkeypatch):
    monkeypatch.setattr(health, "module_available", lambda name: True)
    monkeypatch.setattr(health.shutil, "which", lambda name: None)

    report = client.get("/health").json()

    assert report["status"] == "degraded"
    assert report["checks"]["ffmpeg"] is False
    assert report["problems"] == [{"check": "ffmpeg", "fix": health.FIX_HINTS["ffmpeg"]}]


@pytest.mark.parametrize(
    ("missing_module", "failed_check"),
    [
        ("whisper", "whisper"),
        ("onnx_asr", "parakeet"),
        ("supertonic", "supertonic"),
        ("ctranslate2", "translation"),
        ("transformers", "translation"),
    ],
)
def test_missing_backend_is_reported(client, monkeypatch, missing_module, failed_check):
    monkeypatch.setattr(health.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(health, "module_available", lambda name: name != missing_module)

    report = client.get("/health").json()

    assert report["status"] == "degraded"
    assert [problem["check"] for problem in report["problems"]] == [failed_check]


def test_unreachable_storage_is_reported(client, everything_installed, monkeypatch):
    monkeypatch.setattr(type(health.get_storage()), "check", lambda self: False)

    report = client.get("/health").json()

    assert report["checks"]["storage"] is False
    assert report["problems"][0]["check"] == "storage"


def test_module_available_without_importing():
    assert health.module_available("json") is True
    assert health.module_available("whisper") is True  # stubbed in conftest, no spec
    assert health.module_available("definitely_not_a_module_xyz") is False
