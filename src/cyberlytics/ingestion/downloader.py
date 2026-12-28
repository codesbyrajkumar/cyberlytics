
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from cyberlytics.storage.manager import StorageManager


class DownloadError(RuntimeError):
    pass


class IntegrityError(DownloadError):
    pass


class DownloadManager:

    def __init__(
        self,
        storage: StorageManager,
        allowed_hosts: set[str],
        timeout: float = 60,
        retries: int = 3,
        max_bytes: int = 512 * 1024 * 1024,
        transport=None,
    ):
        if retries < 1 or max_bytes < 1:
            raise ValueError("Invalid download configuration")

        self.storage = storage
        self.allowed_hosts = {
            host.lower() for host in allowed_hosts
        }
        self.timeout = timeout
        self.retries = retries
        self.max_bytes = max_bytes
        self.transport = transport

    def validate_url(self, url: str):

        parsed = urlsplit(url)

        if parsed.scheme != "https":
            raise ValueError("Only HTTPS is permitted")

        if parsed.hostname not in self.allowed_hosts:
            raise ValueError("Host is not approved")

        if parsed.username or parsed.password:
            raise ValueError("URL credentials are prohibited")

        if parsed.port not in (None, 443):
            raise ValueError("Unsupported port")

    def _digest(self, path: Path) -> str:

        with path.open("rb") as file:
            return hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

    def download(
        self,
        url: str,
        relative_path: str,
        expected_sha256: str | None = None,
    ) -> dict:

        self.validate_url(url)

        if expected_sha256 is not None:
            expected_sha256 = expected_sha256.lower()

            if not re.fullmatch(
                r"[a-f0-9]{64}", expected_sha256
            ):
                raise ValueError("Invalid SHA-256 checksum")

        destination = self.storage.resolve(relative_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        partial = self.storage.resolve(
            relative_path + ".part"
        )

        metadata_path = relative_path + ".download.json"
        resume_path = relative_path + ".resume.json"

        if destination.is_file():

            checksum = self._digest(destination)

            cached = (
                self.storage.read_json(metadata_path)
                if self.storage.exists(metadata_path)
                else {}
            )

            trusted = (
                checksum == expected_sha256
                if expected_sha256
                else (
                    cached.get("url") == url
                    and cached.get("sha256") == checksum
                )
            )

            if (
                trusted
                and destination.stat().st_size <= self.max_bytes
            ):
                return {
                    "path": relative_path,
                    "sha256": checksum,
                    "size_bytes": destination.stat().st_size,
                    "cached": True,
                }

        last_error = None

        with httpx.Client(
            timeout=self.timeout,
            follow_redirects=False,
            transport=self.transport,
            headers={"Accept-Encoding": "identity"},
        ) as client:

            for attempt in range(self.retries):

                try:
                    state = (
                        self.storage.read_json(resume_path)
                        if self.storage.exists(resume_path)
                        else {}
                    )

                    can_resume = (
                        partial.exists()
                        and state.get("url") == url
                        and state.get("etag")
                        and not state["etag"].startswith("W/")
                    )

                    if not can_resume:
                        partial.unlink(missing_ok=True)

                    offset = (
                        partial.stat().st_size
                        if partial.exists()
                        else 0
                    )

                    if offset >= self.max_bytes:
                        partial.unlink(missing_ok=True)
                        offset = 0

                    headers = {}

                    if offset:
                        headers["Range"] = f"bytes={offset}-"
                        headers["If-Range"] = state["etag"]

                    with client.stream(
                        "GET",
                        url,
                        headers=headers,
                    ) as response:

                        if response.status_code == 416:
                            partial.unlink(missing_ok=True)
                            raise DownloadError(
                                "Invalid resume range"
                            )

                        response.raise_for_status()

                        if response.status_code not in (200, 206):
                            raise DownloadError(
                                "Unexpected HTTP status"
                            )

                        content_type = response.headers.get(
                            "Content-Type", ""
                        ).lower()

                        if "text/html" in content_type:
                            raise IntegrityError(
                                "HTML response rejected"
                            )

                        encoding = response.headers.get(
                            "Content-Encoding", "identity"
                        ).lower()

                        if encoding != "identity":
                            raise IntegrityError(
                                "Unexpected content encoding"
                            )

                        expected_total = None

                        if response.status_code == 206:

                            content_range = response.headers.get(
                                "Content-Range", ""
                            )

                            match = re.fullmatch(
                                r"bytes (\d+)-(\d+)/(\d+)",
                                content_range,
                            )

                            if (
                                not offset
                                or not match
                                or int(match[1]) != offset
                                or response.headers.get("ETag")
                                != state.get("etag")
                            ):
                                raise IntegrityError(
                                    "Invalid partial response"
                                )

                            expected_total = int(match[3])
                            mode = "ab"

                        else:
                            offset = 0
                            mode = "wb"

                        length = response.headers.get(
                            "Content-Length"
                        )

                        if length is not None:
                            declared_total = offset + int(length)

                            if declared_total > self.max_bytes:
                                raise IntegrityError(
                                    "Download exceeds size limit"
                                )

                            if expected_total is None:
                                expected_total = declared_total

                        if (
                            expected_total is not None
                            and expected_total > self.max_bytes
                        ):
                            raise IntegrityError(
                                "Download exceeds size limit"
                            )

                        self.storage.write_json(
                            resume_path,
                            {
                                "url": url,
                                "etag": response.headers.get("ETag"),
                            },
                        )

                        downloaded = offset

                        with partial.open(mode) as file:

                            for chunk in response.iter_raw(
                                chunk_size=1024 * 1024
                            ):
                                downloaded += len(chunk)

                                if downloaded > self.max_bytes:
                                    raise IntegrityError(
                                        "Download exceeds size limit"
                                    )

                                file.write(chunk)

                        if (
                            expected_total is not None
                            and downloaded != expected_total
                        ):
                            raise DownloadError(
                                "Incomplete download"
                            )

                    checksum = self._digest(partial)

                    if (
                        expected_sha256
                        and checksum != expected_sha256
                    ):
                        raise IntegrityError(
                            "SHA-256 checksum mismatch"
                        )

                    partial.replace(destination)

                    result = {
                        "url": url,
                        "path": relative_path,
                        "sha256": checksum,
                        "size_bytes": destination.stat().st_size,
                        "cached": False,
                    }

                    self.storage.write_json(
                        metadata_path,
                        result,
                    )

                    self.storage.resolve(
                        resume_path
                    ).unlink(missing_ok=True)

                    return result

                except IntegrityError:

                    partial.unlink(missing_ok=True)

                    self.storage.resolve(
                        resume_path
                    ).unlink(missing_ok=True)

                    raise

                except (httpx.HTTPError, DownloadError) as error:

                    last_error = error

                    if attempt + 1 < self.retries:
                        time.sleep(min(2 ** attempt, 8))

        raise DownloadError(
            f"Download failed after {self.retries} attempts"
        ) from last_error
