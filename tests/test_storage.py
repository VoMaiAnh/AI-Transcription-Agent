import boto3
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from moto import mock_aws

from app.storage import LocalStorage, ObjectNotFoundError
from app.storage.s3 import S3Storage


@pytest.fixture()
def local_storage(tmp_path):
    return LocalStorage(tmp_path / "objects")


@pytest.fixture()
def s3_storage():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="syncra-test")
        yield S3Storage("syncra-test", client=client)


@pytest.fixture(params=["local", "s3"])
def storage(request, local_storage, s3_storage):
    return local_storage if request.param == "local" else s3_storage


def _client_for(storage) -> TestClient:
    app = FastAPI()

    @app.get("/file/{key:path}")
    def serve(key: str, request: Request):
        return storage.response(
            key, filename="clip.mp4", range_header=request.headers.get("range")
        )

    return TestClient(app)


def test_put_download_exists_delete(storage, tmp_path):
    source = tmp_path / "in.bin"
    source.write_bytes(b"payload")

    storage.put_file("projects/p1/source/in.bin", source)
    storage.put_bytes("projects/p1/subtitles/a.srt", b"1\n")

    assert storage.exists("projects/p1/source/in.bin")
    out = storage.download("projects/p1/source/in.bin", tmp_path / "work" / "out.bin")
    assert out.read_bytes() == b"payload"

    storage.delete("projects/p1/subtitles/a.srt")
    assert not storage.exists("projects/p1/subtitles/a.srt")
    storage.delete("projects/p1/subtitles/a.srt")  # deleting twice is fine


def test_download_missing_key_raises(storage, tmp_path):
    with pytest.raises(ObjectNotFoundError):
        storage.download("projects/none/source/x.mp4", tmp_path / "x.mp4")


def test_delete_prefix_only_removes_that_project(storage):
    storage.put_bytes("projects/p1/source/a.mp4", b"a")
    storage.put_bytes("projects/p1/renders/b.mp4", b"b")
    storage.put_bytes("projects/p2/source/c.mp4", b"c")

    assert storage.delete_prefix("projects/p1/") == 2
    assert not storage.exists("projects/p1/source/a.mp4")
    assert storage.exists("projects/p2/source/c.mp4")


@pytest.mark.parametrize("bad_key", ["../escape.txt", "/abs/path", "a//b", "a/./b", "a\\b"])
def test_rejects_unsafe_keys(storage, bad_key):
    with pytest.raises(ValueError):
        storage.put_bytes(bad_key, b"x")


def test_response_supports_full_and_ranged_reads(storage):
    storage.put_bytes("projects/p1/renders/clip.mp4", b"0123456789")
    client = _client_for(storage)

    full = client.get("/file/projects/p1/renders/clip.mp4")
    partial = client.get("/file/projects/p1/renders/clip.mp4", headers={"Range": "bytes=3-6"})

    assert full.status_code == 200
    assert full.content == b"0123456789"
    assert full.headers["content-type"] == "video/mp4"
    assert full.headers["content-disposition"] == 'attachment; filename="clip.mp4"'
    assert partial.status_code == 206
    assert partial.content == b"3456"
    assert partial.headers["content-range"] == "bytes 3-6/10"


def test_response_for_missing_key_raises(storage):
    with pytest.raises(ObjectNotFoundError):
        storage.response("projects/p1/renders/none.mp4", filename="none.mp4")


def test_check_reports_reachability(s3_storage):
    assert s3_storage.check() is True
    assert S3Storage("no-such-bucket", client=s3_storage.client).check() is False
