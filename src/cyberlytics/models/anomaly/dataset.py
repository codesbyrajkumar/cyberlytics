
import numpy as np
import pandas as pd
import polars as pl


class AnomalyDatasetBuilder:

    def __init__(self, feature_columns, target="label"):

        self.feature_columns = list(feature_columns)
        self.target = target

        if not self.feature_columns:

            raise ValueError("Empty feature schema")

        if len(set(self.feature_columns)) != len(self.feature_columns):

            raise ValueError("Duplicate features")

        if target in self.feature_columns:

            raise ValueError("Target leakage")

    def validate(self, frame):

        required = self.feature_columns + [self.target]

        if not set(required).issubset(frame.columns):

            raise ValueError("Missing required columns")

        if len(frame) == 0:

            raise ValueError("Empty dataset")

        labels = frame[self.target].to_list()

        if not set(labels).issubset({0, 1}):

            raise ValueError("Invalid target labels")

    def normal_training(self, frame):

        self.validate(frame)

        normal = frame.filter(
            pl.col(self.target) == 0
        )

        if len(normal) == 0:

            raise ValueError("No normal training records")

        return normal.select(
            self.feature_columns + [self.target]
        )

    def evaluation_partition(self, frame):

        self.validate(frame)

        if set(frame[self.target].to_list()) != {0, 1}:

            raise ValueError("Both classes required")

        return frame.select(
            self.feature_columns + [self.target]
        )

    def features_and_target(self, frame):

        self.validate(frame)

        features = frame.select(
            self.feature_columns
        ).to_pandas()

        labels = frame[self.target].to_numpy()

        return features, labels.astype(np.int8)

    def describe(self, frame):

        self.validate(frame)

        labels = frame[self.target].to_numpy()

        return {
            "records": len(frame),
            "features": len(self.feature_columns),
            "normal_records": int(np.sum(labels == 0)),
            "anomaly_records": int(np.sum(labels == 1)),
            "anomaly_ratio": float(np.mean(labels == 1)),
        }

    def overlap(self, first, second):

        left = first.select(
            self.feature_columns
        ).unique()

        right = second.select(
            self.feature_columns
        ).unique()

        return left.join(
            right,
            on=self.feature_columns,
            how="semi",
            nulls_equal=True,
        ).height
