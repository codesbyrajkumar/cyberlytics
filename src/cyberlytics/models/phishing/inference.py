
import time
import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits


class PhishingInferenceEngine:

    def __init__(
        self,
        model,
        feature_columns,
        threshold=0.5,
        threads=2,
    ):

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")

        if threads < 1:
            raise ValueError("Invalid thread count")

        self.feature_columns = list(feature_columns)

        if len(self.feature_columns) != 30:
            raise ValueError("Expected 30 features")

        if len(set(self.feature_columns)) != 30:
            raise ValueError("Duplicate feature names")

        if "label" in self.feature_columns:
            raise ValueError("Target leakage")

        self.model = model
        self.threshold = threshold
        self.threads = threads

        self.positive_index = list(
            model.classes_
        ).index(1)

    def prepare(self, features):

        if isinstance(features, pd.DataFrame):

            if not features.columns.is_unique:
                raise ValueError("Duplicate input columns")

            if set(features.columns) != set(self.feature_columns):
                raise ValueError("Invalid input schema")

            features = features[
                self.feature_columns
            ].to_numpy(dtype=np.float32)

        else:

            features = np.asarray(
                features,
                dtype=np.float32,
            )

        if features.ndim != 2 or features.shape[1] != 30:
            raise ValueError("Invalid feature dimensions")

        if len(features) == 0:
            raise ValueError("Empty feature matrix")

        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features")

        return features

    def predict(self, features):

        features = self.prepare(features)

        with threadpool_limits(limits=self.threads):

            probabilities = self.model.predict_proba(
                features
            )[:, self.positive_index]

        predictions = (
            probabilities >= self.threshold
        ).astype(np.int8)

        return predictions, probabilities

    def benchmark(
        self,
        features,
        batch_size=1024,
        repetitions=30,
    ):

        if batch_size < 1 or repetitions < 1:
            raise ValueError("Invalid benchmark configuration")

        batch = self.prepare(features)[:batch_size]

        self.predict(batch)

        measurements = []

        for _ in range(repetitions):

            started = time.perf_counter()

            self.predict(batch)

            measurements.append(
                (time.perf_counter() - started) * 1000
            )

        median_ms = float(np.median(measurements))

        return {
            "batch_size": len(batch),
            "repetitions": repetitions,
            "threads": self.threads,
            "median_ms": median_ms,
            "p95_ms": float(np.percentile(measurements, 95)),
            "minimum_ms": float(np.min(measurements)),
            "amortized_latency_us": (
                median_ms * 1000 / len(batch)
            ),
            "records_per_second": (
                len(batch) * 1000 / median_ms
            ),
        }
