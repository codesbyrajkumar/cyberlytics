
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


class StorageManager:

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, relative_path: str | Path) -> Path:

        relative_path = Path(relative_path)

        if relative_path.is_absolute():
            raise ValueError("Absolute paths are not allowed")

        path = (self.root / relative_path).resolve()

        if not path.is_relative_to(self.root):
            raise ValueError("Path escapes storage root")

        return path

    def exists(self, relative_path: str | Path) -> bool:
        return self.resolve(relative_path).exists()

    def mkdir(self, relative_path: str | Path) -> Path:

        path = self.resolve(relative_path)
        path.mkdir(parents=True, exist_ok=True)

        return path

    def write_bytes(
        self,
        relative_path: str | Path,
        content: bytes,
    ) -> Path:

        destination = self.resolve(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        fd, temporary = tempfile.mkstemp(
            dir=destination.parent,
            prefix=".tmp_",
        )

        try:
            with os.fdopen(fd, "wb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary, destination)

        finally:
            Path(temporary).unlink(missing_ok=True)

        return destination

    def read_bytes(
        self,
        relative_path: str | Path,
    ) -> bytes:

        return self.resolve(relative_path).read_bytes()

    def write_json(
        self,
        relative_path: str | Path,
        data: Any,
    ) -> Path:

        content = json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        return self.write_bytes(relative_path, content)

    def read_json(self, relative_path: str | Path) -> Any:

        return json.loads(self.read_bytes(relative_path))

    def checksum(self, relative_path: str | Path) -> str:

        with self.resolve(relative_path).open("rb") as file:
            return hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

    def copy_from(
        self,
        source: str | Path,
        relative_path: str | Path,
    ) -> Path:

        source = Path(source)

        if not source.is_file():
            raise FileNotFoundError(source)

        destination = self.resolve(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        fd, temporary = tempfile.mkstemp(
            dir=destination.parent,
            prefix=".copy_",
        )

        try:
            with source.open("rb") as reader:
                with os.fdopen(fd, "wb") as writer:
                    shutil.copyfileobj(
                        reader,
                        writer,
                        length=1024 * 1024,
                    )

                    writer.flush()
                    os.fsync(writer.fileno())

            os.replace(temporary, destination)

        finally:
            Path(temporary).unlink(missing_ok=True)

        return destination

    def verify(
        self,
        relative_path: str | Path,
        expected_checksum: str,
    ) -> bool:

        if not self.exists(relative_path):
            return False

        return self.checksum(
            relative_path
        ) == expected_checksum
