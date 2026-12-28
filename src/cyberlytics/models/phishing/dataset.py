
import numpy as np
import pandas as pd


class PhishingDataset:

    SPLITS = (
        "train",
        "validation",
        "test",
    )

    def __init__(
        self,
        storage,
        feature_columns,
        base_path="data/processed/phishing/uci_phishing",
    ):

        self.storage = storage
        self.feature_columns = list(feature_columns)
        self.base_path = base_path

        if len(self.feature_columns) != 30:
            raise ValueError("Expected 30 features")

        if len(set(self.feature_columns)) != 30:
            raise ValueError("Duplicate feature names")

        if "label" in self.feature_columns:
            raise ValueError("Target leakage")

    def load(self, split, expected_sha256=None):

        if split not in self.SPLITS:
            raise ValueError("Invalid partition")

        relative_path = (
            f"{self.base_path}/{split}.parquet"
        )

        if expected_sha256 is not None:

            if not self.storage.verify(
                relative_path,
                expected_sha256,
            ):

                raise ValueError("Dataset checksum mismatch")

        frame = pd.read_parquet(
            self.storage.resolve(relative_path)
        )

        return self.features_and_target(frame)

    def features_and_target(self, frame):

        features = frame[
            self.feature_columns
        ].to_numpy(dtype=np.float32)

        labels = frame["label"].to_numpy()

        if len(features) == 0:
            raise ValueError("Empty dataset")

        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features")

        if set(labels) != {0, 1}:
            raise ValueError("Invalid target labels")

        return features, labels.astype(np.int8)
