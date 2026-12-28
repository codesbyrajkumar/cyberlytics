
import math

import numpy as np
import polars as pl


class ExploratoryAnalyzer:

    @staticmethod
    def finite_value(value):

        if value is None:
            return None

        value = float(value)

        return value if math.isfinite(value) else None

    def numerical_summary(self, frame, columns):

        results = []

        for column in columns:

            values = frame[column].cast(pl.Float64)

            results.append({
                "feature": column,
                "count": len(values),
                "missing": values.null_count(),
                "unique": values.n_unique(),
                "mean": self.finite_value(values.mean()),
                "std": self.finite_value(values.std()),
                "min": self.finite_value(values.min()),
                "q01": self.finite_value(values.quantile(0.01)),
                "q25": self.finite_value(values.quantile(0.25)),
                "median": self.finite_value(values.median()),
                "q75": self.finite_value(values.quantile(0.75)),
                "q99": self.finite_value(values.quantile(0.99)),
                "max": self.finite_value(values.max()),
                "skewness": self.finite_value(values.skew()),
                "zero_count": int((values == 0).sum()),
            })

        return results

    def categorical_summary(self, frame, columns):

        results = []

        for column in columns:

            values = frame[column]

            distribution = (
                frame.group_by(column)
                .agg(pl.len().alias("records"))
                .sort("records", descending=True)
            )

            results.append({
                "feature": column,
                "cardinality": values.n_unique(),
                "missing": values.null_count(),
                "top_values": distribution.head(10).to_dicts(),
            })

        return results

    def class_distribution(self, frame, target):

        return (
            frame.group_by(target)
            .agg(pl.len().alias("records"))
            .with_columns(
                (
                    pl.col("records")
                    / frame.height
                    * 100
                ).alias("percentage")
            )
            .sort("records", descending=True)
            .to_dicts()
        )

    def imbalance_ratio(self, frame, target):

        distribution = self.class_distribution(
            frame,
            target,
        )

        counts = [
            row["records"]
            for row in distribution
        ]

        if not counts:
            raise ValueError("Empty target distribution")

        return max(counts) / min(counts)

    def constant_features(self, frame, columns):

        return [
            column
            for column in columns
            if frame[column].drop_nulls().n_unique() <= 1
        ]

    def correlation_matrix(self, frame, columns):

        return (
            frame.select(list(columns))
            .to_pandas()
            .corr(method="pearson")
        )

    def highly_correlated_pairs(
        self,
        correlation,
        threshold=0.95,
    ):

        if not 0 < threshold <= 1:
            raise ValueError("Invalid correlation threshold")

        results = []

        columns = correlation.columns.tolist()

        for i, first in enumerate(columns):

            for second in columns[i + 1:]:

                value = correlation.loc[first, second]

                if np.isfinite(value) and abs(value) >= threshold:

                    results.append({
                        "feature_1": first,
                        "feature_2": second,
                        "correlation": float(value),
                    })

        return sorted(
            results,
            key=lambda row: abs(row["correlation"]),
            reverse=True,
        )
