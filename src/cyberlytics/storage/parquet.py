
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl


class ParquetStore:

    def __init__(self, storage):

        self.storage = storage

    def write(self, frame, relative_path):

        with TemporaryDirectory() as directory:

            temporary = (
                Path(directory) / "dataset.parquet"
            )

            frame.write_parquet(
                temporary,
                compression="zstd",
                compression_level=3,
                statistics=True,
                row_group_size=10000,
            )

            destination = self.storage.copy_from(
                temporary,
                relative_path,
            )

        return {
            "relative_path": str(relative_path),
            "rows": frame.height,
            "columns": frame.width,
            "size_bytes": destination.stat().st_size,
            "sha256": self.storage.checksum(
                relative_path
            ),
        }

    def read(self, relative_path):

        return pl.read_parquet(
            self.storage.resolve(relative_path)
        )

    def scan(self, relative_path):

        return pl.scan_parquet(
            self.storage.resolve(relative_path)
        )
