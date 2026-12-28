
import hashlib
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from cyberlytics.storage.manager import StorageManager


class SourceSync:

    DEFAULT_PATHS = (
        "src",
        "configs",
        "tests",
        "scripts",
        "dashboard",
        "docs",
        "notebooks",
        ".github",
        ".gitignore",
        ".env.example",
        "pyproject.toml",
        "README.md",
        "requirements.lock",
        "LICENSE",
        "Dockerfile",
        "docker-compose.yml",
    )

    EXCLUDED = {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        ".git",
        ".env",
        ".ipynb_checkpoints",
    }

    def __init__(
        self,
        project_root: str | Path,
        storage: StorageManager,
    ):
        self.project_root = Path(project_root).resolve()
        self.storage = storage

    def _filter(self, member: tarfile.TarInfo):

        parts = Path(member.name).parts

        if any(part in self.EXCLUDED for part in parts):
            return None

        if any(part.endswith(".egg-info") for part in parts):
            return None

        if member.name.endswith((".pyc", ".pyo", ".pem", ".key")):
            return None

        if not (member.isfile() or member.isdir()):
            return None

        return member

    def backup(self) -> dict:

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )

        name = f"cyberlytics_{timestamp}_{uuid4().hex[:8]}.tar.gz"

        relative_path = f"backups/source/{name}"

        with tempfile.TemporaryDirectory() as directory:

            archive_path = Path(directory) / name

            with tarfile.open(archive_path, "w:gz") as archive:

                for name in self.DEFAULT_PATHS:

                    source = self.project_root / name

                    if source.exists() and not source.is_symlink():
                        archive.add(
                            source,
                            arcname=name,
                            filter=self._filter,
                        )

            with archive_path.open("rb") as file:
                checksum = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()

            self.storage.copy_from(
                archive_path,
                relative_path,
            )

        if not self.storage.verify(relative_path, checksum):
            raise IOError("Backup integrity verification failed")

        metadata = {
            "path": relative_path,
            "sha256": checksum,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "size_bytes": self.storage.resolve(
                relative_path
            ).stat().st_size,
        }

        self.storage.write_json(
            "backups/source/latest.json",
            metadata,
        )

        return metadata

    def latest(self) -> dict | None:

        path = "backups/source/latest.json"

        if not self.storage.exists(path):
            return None

        return self.storage.read_json(path)

    def restore(
        self,
        metadata: dict | None = None,
    ) -> Path:

        metadata = metadata or self.latest()

        if metadata is None:
            raise FileNotFoundError("No source backup available")

        relative_path = metadata["path"]

        if not self.storage.verify(
            relative_path,
            metadata["sha256"],
        ):
            raise IOError("Backup checksum mismatch")

        archive_path = self.storage.resolve(relative_path)

        if self.project_root.exists():
            if any(self.project_root.iterdir()):
                raise FileExistsError(
                    "Restore destination must be empty"
                )

        self.project_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tarfile.open(archive_path, "r:gz") as archive:

            members = archive.getmembers()

            for member in members:

                path = Path(member.name)

                destination = (
                    self.project_root / path
                ).resolve()

                if path.is_absolute():
                    raise ValueError("Unsafe archive path")

                if not destination.is_relative_to(
                    self.project_root
                ):
                    raise ValueError("Archive path traversal")

                if not (
                    member.isfile() or member.isdir()
                ):
                    raise ValueError("Unsupported archive member")

            archive.extractall(
                self.project_root,
                members=members,
                filter="data",
            )

        return self.project_root
