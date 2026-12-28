
import polars as pl


class DataQualityAnalyzer:

    def missing_values(self, frame: pl.DataFrame) -> dict:

        counts = frame.null_count().row(
            0,
            named=True,
        )

        return {
            "total_missing": sum(counts.values()),
            "affected_columns": {
                column: count
                for column, count in counts.items()
                if count > 0
            },
        }

    def numerical_integrity(
        self,
        frame: pl.DataFrame,
        columns,
    ) -> dict:

        results = {}

        for column in columns:

            values = frame[column].cast(pl.Float64)

            nan_count = int(
                values.is_nan().sum()
            )

            infinite_count = int(
                values.is_infinite().sum()
            )

            negative_count = int(
                (values < 0).sum()
            )

            if nan_count or infinite_count or negative_count:

                results[column] = {
                    "nan": nan_count,
                    "infinite": infinite_count,
                    "negative": negative_count,
                }

        return results

    def categorical_integrity(
        self,
        frame: pl.DataFrame,
        columns,
    ) -> dict:

        results = {}

        for column in columns:

            values = frame[column].cast(pl.String)

            results[column] = {
                "unique_values": values.n_unique(),
                "null_count": values.null_count(),
                "empty_count": int(
                    (
                        values.str.strip_chars() == ""
                    ).sum()
                ),
            }

        return results

    def duplicate_analysis(
        self,
        frame: pl.DataFrame,
        feature_columns,
        target_columns,
    ) -> dict:

        features = list(feature_columns)
        targets = list(target_columns)

        unique_features = frame.select(
            features
        ).unique().height

        unique_records = frame.select(
            features + targets
        ).unique().height

        groups = frame.group_by(features).agg(
            pl.len().alias("records"),
            pl.struct(targets)
            .n_unique()
            .alias("target_variants"),
        )

        conflicts = groups.filter(
            pl.col("target_variants") > 1
        )

        return {
            "total_records": frame.height,
            "unique_feature_vectors": unique_features,
            "unique_feature_target_records": unique_records,
            "duplicate_feature_rows": (
                frame.height - unique_features
            ),
            "duplicate_feature_target_rows": (
                frame.height - unique_records
            ),
            "conflicting_feature_groups": conflicts.height,
            "conflicting_target_rows": int(
                conflicts["records"].sum()
            ),
        }

    def analyze(
        self,
        frame: pl.DataFrame,
        feature_columns,
        numerical_columns,
        categorical_columns,
        target_columns,
    ) -> dict:

        return {
            "rows": frame.height,
            "columns": frame.width,
            "memory_mb": round(
                frame.estimated_size("mb"),
                4,
            ),
            "missing_values": self.missing_values(
                frame
            ),
            "numerical_integrity": self.numerical_integrity(
                frame,
                numerical_columns,
            ),
            "categorical_integrity": self.categorical_integrity(
                frame,
                categorical_columns,
            ),
            "duplicates": self.duplicate_analysis(
                frame,
                feature_columns,
                target_columns,
            ),
        }
