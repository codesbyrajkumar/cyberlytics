
import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from cyberlytics.storage.manager import StorageManager


class Checkpoint(BaseModel):

    stage: str
    status: Literal[
        "pending",
        "running",
        "completed",
        "failed",
    ]

    progress: float = Field(ge=0, le=100)

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    metadata: dict[str, Any] = Field(default_factory=dict)


class CheckpointManager:

    def __init__(self, storage: StorageManager):
        self.storage = storage

    def _path(self, stage: str) -> str:

        if not re.fullmatch(r"[A-Za-z0-9_-]+", stage):
            raise ValueError("Invalid stage name")

        return f"checkpoints/{stage}.json"

    def save(
        self,
        stage: str,
        status: Literal[
            "pending",
            "running",
            "completed",
            "failed",
        ],
        progress: float,
        metadata: dict | None = None,
    ) -> Checkpoint:

        checkpoint = Checkpoint(
            stage=stage,
            status=status,
            progress=progress,
            metadata=metadata or {},
        )

        if status == "completed" and progress != 100:
            raise ValueError(
                "Completed checkpoints require 100% progress"
            )

        self.storage.write_json(
            self._path(stage),
            checkpoint.model_dump(mode="json"),
        )

        return checkpoint

    def load(self, stage: str) -> Checkpoint | None:

        path = self._path(stage)

        if not self.storage.exists(path):
            return None

        return Checkpoint.model_validate(
            self.storage.read_json(path)
        )

    def is_completed(self, stage: str) -> bool:

        checkpoint = self.load(stage)

        return (
            checkpoint is not None
            and checkpoint.status == "completed"
            and checkpoint.progress == 100
        )

    def list_checkpoints(self) -> list[Checkpoint]:

        directory = self.storage.resolve("checkpoints")

        if not directory.exists():
            return []

        checkpoints = []

        for path in sorted(directory.glob("*.json")):
            checkpoint = self.load(path.stem)

            if checkpoint is not None:
                checkpoints.append(checkpoint)

        return checkpoints
