
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


class PhishingPreprocessor:

    def __init__(self, feature_columns, seed=42):

        self.feature_columns = list(feature_columns)
        self.seed = seed

        if len(self.feature_columns) != 30:
            raise ValueError("Expected 30 features")

        if len(set(self.feature_columns)) != 30:
            raise ValueError("Duplicate feature names")

        if "label" in self.feature_columns:
            raise ValueError("Target leakage")

    def clean(self, frame):

        required = self.feature_columns + ["label"]

        if not set(required).issubset(frame.columns):
            raise ValueError("Missing required columns")

        frame = frame[required].copy()

        for column in required:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="raise",
            )

        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Nonfinite dataset values")

        if set(frame["label"]) != {0, 1}:
            raise ValueError("Invalid target labels")

        original_records = len(frame)

        conflicting = (
            frame.groupby(
                self.feature_columns,
                dropna=False,
            )["label"]
            .transform("nunique")
            .gt(1)
        )

        conflicting_rows = int(conflicting.sum())

        frame = frame.loc[~conflicting].copy()

        before_deduplication = len(frame)

        frame = frame.drop_duplicates(
            subset=self.feature_columns
        ).reset_index(drop=True)

        duplicates_removed = (
            before_deduplication - len(frame)
        )

        if set(frame["label"]) != {0, 1}:
            raise ValueError("Insufficient target classes")

        report = {
            "original_records": original_records,
            "conflicting_rows_removed": conflicting_rows,
            "duplicate_rows_removed": duplicates_removed,
            "clean_records": len(frame),
            "legitimate_records": int(
                (frame["label"] == 0).sum()
            ),
            "phishing_records": int(
                (frame["label"] == 1).sum()
            ),
        }

        return frame, report

    def split(
        self,
        frame,
        test_size=0.2,
        validation_size=0.2,
    ):

        if not 0 < test_size < 1:
            raise ValueError("Invalid test size")

        if not 0 < validation_size < 1:
            raise ValueError("Invalid validation size")

        remaining, test = train_test_split(
            frame,
            test_size=test_size,
            stratify=frame["label"],
            random_state=self.seed,
        )

        train, validation = train_test_split(
            remaining,
            test_size=validation_size,
            stratify=remaining["label"],
            random_state=self.seed,
        )

        return {
            "train": train.reset_index(drop=True),
            "validation": validation.reset_index(drop=True),
            "test": test.reset_index(drop=True),
        }

    def overlap(self, first, second):

        first_vectors = set(
            first[self.feature_columns].itertuples(
                index=False,
                name=None,
            )
        )

        second_vectors = set(
            second[self.feature_columns].itertuples(
                index=False,
                name=None,
            )
        )

        return len(
            first_vectors.intersection(second_vectors)
        )
