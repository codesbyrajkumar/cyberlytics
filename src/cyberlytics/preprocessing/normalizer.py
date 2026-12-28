
import polars as pl


class DataNormalizer:

    def normalize(
        self,
        frame,
        numerical_columns,
        categorical_columns,
    ):

        expressions = []

        for column in numerical_columns:

            value = pl.col(column).cast(pl.Float64)

            expressions.append(
                pl.when(value.is_finite())
                .then(value)
                .otherwise(None)
                .alias(column)
            )

        for column in categorical_columns:

            value = (
                pl.col(column)
                .cast(pl.String)
                .str.strip_chars()
                .str.to_lowercase()
            )

            expressions.append(
                pl.when(value == "")
                .then(None)
                .otherwise(value)
                .alias(column)
            )

        return frame.with_columns(expressions)

    def clean_training(
        self,
        frame,
        feature_columns,
        target_columns,
    ):

        features = list(feature_columns)
        targets = list(target_columns)

        conflicts = (
            frame.group_by(features)
            .agg(
                pl.struct(targets)
                .n_unique()
                .alias("target_variants")
            )
            .filter(
                pl.col("target_variants") > 1
            )
            .select(features)
        )

        clean = frame.join(
            conflicts,
            on=features,
            how="anti",
            nulls_equal=True,
        )

        conflict_rows = frame.height - clean.height

        unique = clean.unique(
            subset=features,
            keep="first",
            maintain_order=True,
        )

        report = {
            "original_rows": frame.height,
            "conflicting_groups": conflicts.height,
            "conflicting_rows_removed": conflict_rows,
            "duplicate_rows_removed": (
                clean.height - unique.height
            ),
            "remaining_rows": unique.height,
        }

        return unique, report
