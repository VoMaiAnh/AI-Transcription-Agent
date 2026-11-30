"""
Tests for bug C7: in production, refreshing a deep link such as
/editor/<id> returned 404 because only "/" served the frontend.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

INDEX = "<!doctype html><title>SYNCRA</title><div id=root></div>"
PROJECT_ID = "379a89b9-0bef-4f50-8e38-853afd395f22"


@pytest.fixture()
def dist(tmp_path):
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "Logo" / "V2").mkdir(parents=True)
    (root / "index.html").write_text(INDEX, encoding="utf-8")
    (root / "assets" / "index-abc123.js").write_text("console.log('app')", encoding="utf-8")
    (root / "vite.svg").write_text("<svg/>", encoding="utf-8")
    (root / "Logo" / "V2" / "Logo2_without_BG.png").write_bytes(b"\x89PNG fake")
    # Outside the build folder: must never be reachable.
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    return root


@pytest.fixture()
def client(dist):
    return TestClient(create_app(frontend_dist=dist))


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/editor",
        f"/editor/{PROJECT_ID}",
        f"/studio/{PROJECT_ID}",
        "/archive",
        "/status",
        "/some/unknown/page",
    ],
)
def test_page_paths_serve_the_app(client, path):
    response = client.get(path)

    assert response.status_code == 200
    assert response.text == INDEX
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-cache"


def test_head_request_on_a_deep_link(client):
    response = client.head(f"/editor/{PROJECT_ID}")

    assert response.status_code == 200
    assert response.content == b""


@pytest.mark.parametrize(
    ("path", "body", "content_type"),
    [
        ("/vite.svg", b"<svg/>", "image/svg+xml"),
        ("/Logo/V2/Logo2_without_BG.png", b"\x89PNG fake", "image/png"),
        # The JavaScript type comes from the OS registry on Windows; both are valid.
        ("/assets/index-abc123.js", b"console.log('app')", ("text/javascript", "application/javascript")),
    ],
)
def test_build_files_are_served_as_files(client, path, body, content_type):
    response = client.get(path)

    assert response.status_code == 200
    assert response.content == body
    assert response.headers["content-type"].startswith(content_type)


@pytest.mark.parametrize(
    "path",
    [
        "/assets/missing.js",
        "/missing.png",
        "/Logo/V9/nope.png",
        "/favicon.ico",
    ],
)
def test_missing_files_are_404_not_the_app(client, path):
    response = client.get(path)

    assert response.status_code == 404
    assert INDEX not in response.text


@pytest.mark.parametrize(
    "path",
    [
        "/api",
        "/api/v1/does-not-exist",
        f"/api/v1/transcription/{PROJECT_ID}/nope",
        "/docs/extra",
    ],
)
def test_api_and_docs_paths_are_never_answered_with_the_app(client, path):
    response = client.get(path)

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")


def test_status_codes_for_wrong_methods(client):
    """Documents a side effect of the GET catch-all (see the C7 log entry)."""
    # Unknown path with a non-GET method: the catch-all matches the path only.
    assert client.post("/api/v1/typo").status_code == 405
    # GET on a POST-only API route: the catch-all is a full match and refuses.
    assert client.get("/api/v1/transcribe").status_code == 404


def test_real_routes_still_win(client):
    assert client.get("/api/v1/list").json() == {"transcriptions": [], "total": 0}
    assert client.get("/health").json()["checks"]["database"] is True
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/..%2fsecret.txt",
        "/%2e%2e/secret.txt",
        "/Logo/..%2f..%2fsecret.txt",
        "/C:%2fWindows%2fwin.ini",
    ],
)
def test_paths_cannot_escape_the_build_folder(client, path):
    response = client.get(path)

    assert response.status_code == 404
    assert "do not serve" not in response.text


def test_without_a_build_root_returns_api_info_and_pages_404(tmp_path):
    client = TestClient(create_app(frontend_dist=tmp_path / "no-build"))

    root = client.get("/")
    page = client.get(f"/editor/{PROJECT_ID}")

    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"
    assert page.status_code == 404
