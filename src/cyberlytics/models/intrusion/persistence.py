
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib


class ModelStore:

    def __init__(self, storage):

        self.storage = storage

    def save(self, pipeline, relative_path):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "model.joblib"

            joblib.dump(
                pipeline,
                path,
                compress=3,
            )

            self.storage.copy_from(
                path,
                relative_path,
            )

        destination = self.storage.resolve(
            relative_path
        )

        return {
            "relative_path": relative_path,
            "size_bytes": destination.stat().st_size,
            "sha256": self.storage.checksum(
                relative_path
            ),
        }

    def load(
        self,
        relative_path,
        expected_sha256,
    ):

        if not self.storage.verify(
            relative_path,
            expected_sha256,
        ):

            raise ValueError(
                "Model checksum verification failed"
            )

        return joblib.load(
            self.storage.resolve(relative_path)
        )
