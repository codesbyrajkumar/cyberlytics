
import polars as pl


class LeakageDetector:

    def analyze(
        self,
        train: pl.DataFrame,
        test: pl.DataFrame,
        feature_columns,
    ) -> dict:

        features = list(feature_columns)

        if not features:
            raise ValueError(
                "Feature columns cannot be empty"
            )

        train_unique = train.select(
            features
        ).unique()

        test_unique = test.select(
            features
        ).unique()

        overlapping_vectors = train_unique.join(
            test_unique,
            on=features,
            how="semi",
            nulls_equal=True,
        )

        train_overlap = train.join(
            test_unique,
            on=features,
            how="semi",
            nulls_equal=True,
        )

        test_overlap = test.join(
            train_unique,
            on=features,
            how="semi",
            nulls_equal=True,
        )

        return {
            "training_records": train.height,
            "testing_records": test.height,
            "unique_training_vectors": train_unique.height,
            "unique_testing_vectors": test_unique.height,
            "overlapping_unique_vectors": (
                overlapping_vectors.height
            ),
            "overlapping_training_rows": train_overlap.height,
            "overlapping_testing_rows": test_overlap.height,
            "training_overlap_pct": round(
                100 * train_overlap.height
                / max(train.height, 1),
                6,
            ),
            "testing_overlap_pct": round(
                100 * test_overlap.height
                / max(test.height, 1),
                6,
            ),
            "leakage_detected": (
                overlapping_vectors.height > 0
            ),
        }

    def remove_training_overlap(
        self,
        train: pl.DataFrame,
        test: pl.DataFrame,
        feature_columns,
    ) -> pl.DataFrame:

        features = list(feature_columns)

        if not features:
            raise ValueError(
                "Feature columns cannot be empty"
            )

        test_unique = test.select(
            features
        ).unique()

        return train.join(
            test_unique,
            on=features,
            how="anti",
            nulls_equal=True,
        )
