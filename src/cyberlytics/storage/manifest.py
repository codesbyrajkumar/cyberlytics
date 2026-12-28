
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from cyberlytics.storage.manager import StorageManager


class ArtifactManifest(BaseModel):

    artifact_id: str = Field(
        default_factory=lambda: uuid4().hex
    )

    name: str
    version: str
    category: str
    relative_path: str
    size_bytes: int = Field(ge=0)
    sha256: str
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ManifestRegistry:

    def __init__(self, storage: StorageManager):
        self.storage = storage

    def register(
        self,
        relative_path: str,
        category: str,
        version: str = "1.0.0",
        source: str | None = None,
        metadata: dict | None = None,
    ) -> ArtifactManifest:

        path = self.storage.resolve(relative_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        manifest = ArtifactManifest(
            name=path.name,
            version=version,
            category=category,
            relative_path=relative_path,
            size_bytes=path.stat().st_size,
            sha256=self.storage.checksum(relative_path),
            source=source,
            metadata=metadata or {},
        )

        self.storage.write_json(
            f"manifests/artifacts/{manifest.artifact_id}.json",
            manifest.model_dump(mode="json"),
        )

        return manifest

    def load(self, artifact_id: str) -> ArtifactManifest:

        data = self.storage.read_json(
            f"manifests/artifacts/{artifact_id}.json"
        )

        return ArtifactManifest.model_validate(data)

    def verify(self, artifact_id: str) -> bool:

        manifest = self.load(artifact_id)

        return self.storage.verify(
            manifest.relative_path,
            manifest.sha256,
        )

    def list_artifacts(self) -> list[ArtifactManifest]:

        directory = self.storage.resolve(
            "manifests/artifacts"
        )

        if not directory.exists():
            return []

        return [
            self.load(path.stem)
            for path in sorted(directory.glob("*.json"))
        ]
