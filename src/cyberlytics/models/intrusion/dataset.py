
import polars as pl

from cyberlytics.ingestion.unsw_nb15 import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)


class IntrusionDataset:

    SPLITS = (
        "train",
        "validation",
        "test",
    )

    def __init__(
        self,
        storage,
        base_path="data/processed/intrusion/unsw_nb15",
    ):

        self.storage = storage
        self.base_path = base_path

    def load(self, split):

        if split not in self.SPLITS:
            raise ValueError("Invalid dataset split")

        path = self.storage.resolve(
            f"{self.base_path}/{split}.parquet"
        )

        frame = pl.read_parquet(path)

        required = set(
            FEATURE_COLUMNS + TARGET_COLUMNS
        )

        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        if frame.height == 0:
            raise ValueError("Empty dataset")

        return frame

    def features_and_target(
        self,
        frame,
        target="label",
    ):

        if target not in TARGET_COLUMNS:
            raise ValueError("Unsupported target")

        features = frame.select(
            list(FEATURE_COLUMNS)
        ).to_pandas()

        labels = frame[target].to_numpy()

        return features, labels
