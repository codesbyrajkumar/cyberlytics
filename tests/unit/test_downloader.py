
import hashlib

import httpx
import pytest

from cyberlytics.ingestion.downloader import (
    DownloadManager,
    DownloadError,
    IntegrityError,
)

from cyberlytics.storage.manager import StorageManager


URL = "https://example.com/dataset.csv"

CONTENT = b"feature,label\n10,0\n20,1\n"

CHECKSUM = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def storage(tmp_path):
    return StorageManager(tmp_path)


def make_manager(storage, handler, **kwargs):

    return DownloadManager(
        storage=storage,
        allowed_hosts={"example.com"},
        transport=httpx.MockTransport(handler),
        retries=1,
        **kwargs,
    )


def success_response(request):

    return httpx.Response(
        200,
        stream=httpx.ByteStream(CONTENT),
        headers={"Content-Type": "text/csv"},
    )


def test_download(storage):

    manager = make_manager(storage, success_response)

    result = manager.download(URL, "dataset.csv")

    assert result["size_bytes"] == len(CONTENT)

    assert storage.read_bytes(
        "dataset.csv"
    ) == CONTENT


def test_checksum(storage):

    manager = make_manager(storage, success_response)

    result = manager.download(
        URL,
        "dataset.csv",
        expected_sha256=CHECKSUM,
    )

    assert result["sha256"] == CHECKSUM


def test_invalid_checksum(storage):

    manager = make_manager(storage, success_response)

    with pytest.raises(IntegrityError):

        manager.download(
            URL,
            "dataset.csv",
            expected_sha256="0" * 64,
        )

    assert not storage.exists("dataset.csv")


def test_cache(storage):

    manager = make_manager(storage, success_response)

    first = manager.download(URL, "dataset.csv")
    second = manager.download(URL, "dataset.csv")

    assert first["cached"] is False
    assert second["cached"] is True


def test_corrupted_cache(storage):

    manager = make_manager(storage, success_response)

    manager.download(URL, "dataset.csv")

    storage.write_bytes(
        "dataset.csv",
        b"corrupted",
    )

    result = manager.download(URL, "dataset.csv")

    assert result["cached"] is False
    assert result["sha256"] == CHECKSUM


def test_http_rejected(storage):

    manager = make_manager(storage, success_response)

    with pytest.raises(ValueError):

        manager.download(
            "http://example.com/dataset.csv",
            "dataset.csv",
        )


def test_unapproved_host(storage):

    manager = make_manager(storage, success_response)

    with pytest.raises(ValueError):

        manager.download(
            "https://unapproved.example/data.csv",
            "dataset.csv",
        )


def test_size_limit(storage):

    manager = make_manager(
        storage,
        success_response,
        max_bytes=5,
    )

    with pytest.raises(IntegrityError):
        manager.download(URL, "dataset.csv")


def test_http_failure(storage):

    def handler(request):
        return httpx.Response(404)

    manager = make_manager(storage, handler)

    with pytest.raises(DownloadError):
        manager.download(URL, "dataset.csv")


def test_html_rejected(storage):

    def handler(request):

        return httpx.Response(
            200,
            content=b"<html>Login required</html>",
            headers={"Content-Type": "text/html"},
        )

    manager = make_manager(storage, handler)

    with pytest.raises(IntegrityError):
        manager.download(URL, "dataset.csv")


def test_resume_download(storage):

    offset = 8

    storage.write_bytes(
        "dataset.csv.part",
        CONTENT[:offset],
    )

    storage.write_json(
        "dataset.csv.resume.json",
        {
            "url": URL,
            "etag": '"version1"',
        },
    )

    def handler(request):

        assert request.headers["Range"] == f"bytes={offset}-"

        return httpx.Response(
            206,
            stream=httpx.ByteStream(CONTENT[offset:]),
            headers={
                "Content-Type": "text/csv",
                "ETag": '"version1"',
                "Content-Range": (
                    f"bytes {offset}-{len(CONTENT)-1}"
                    f"/{len(CONTENT)}"
                ),
                "Content-Length": str(
                    len(CONTENT) - offset
                ),
            },
        )

    manager = make_manager(storage, handler)

    result = manager.download(
        URL,
        "dataset.csv",
        expected_sha256=CHECKSUM,
    )

    assert result["sha256"] == CHECKSUM
    assert not storage.exists("dataset.csv.part")


def test_redirect_rejected(storage):

    def handler(request):

        return httpx.Response(
            302,
            headers={
                "Location": "https://unapproved.example/data"
            },
        )

    manager = make_manager(storage, handler)

    with pytest.raises(DownloadError):
        manager.download(URL, "dataset.csv")


def test_path_traversal(storage):

    manager = make_manager(storage, success_response)

    with pytest.raises(ValueError):
        manager.download(URL, "../outside.csv")
