
import time
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


def validate_matrix(X, dimension=None):

    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2 or len(X) == 0 or X.shape[1] == 0:
        raise ValueError("Invalid feature matrix")

    if dimension is not None and X.shape[1] != dimension:
        raise ValueError("Feature dimension mismatch")

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite features")

    return X


class IsolationForestDetector:

    def __init__(
        self,
        seed=42,
        threads=2,
        n_estimators=150,
        max_samples=1024,
    ):

        self.threads = threads
        self.dimension = None

        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            n_jobs=threads,
            random_state=seed,
        )

    def fit(self, X):

        X = validate_matrix(X)

        with threadpool_limits(limits=self.threads):

            self.model.fit(X)

        self.dimension = X.shape[1]

        return self

    def score(self, X):

        if self.dimension is None:
            raise RuntimeError("Detector not fitted")

        X = validate_matrix(X, self.dimension)

        with threadpool_limits(limits=self.threads):

            return -self.model.score_samples(X)


class NeuralAutoencoder:

    def __init__(
        self,
        seed=42,
        threads=2,
        max_epochs=30,
        patience=5,
        batch_size=128,
    ):

        if max_epochs < 1 or patience < 1 or batch_size < 1:
            raise ValueError("Invalid training configuration")

        self.seed = seed
        self.threads = threads
        self.max_epochs = max_epochs
        self.patience = patience
        self.dimension = None
        self.history = []

        self.model = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16, 32, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            batch_size=batch_size,
            max_iter=1,
            shuffle=True,
            random_state=seed,
        )

    def prepare(self, X):

        X = validate_matrix(X, self.dimension)

        return np.clip(X, -10, 10)

    def fit(self, X):

        X = validate_matrix(X)

        if len(X) < 20:
            raise ValueError("Insufficient training records")

        self.dimension = X.shape[1]

        X = self.prepare(X)

        training, holdout = train_test_split(
            X,
            test_size=0.1,
            random_state=self.seed,
        )

        best_loss = float("inf")
        best_weights = None
        stale = 0

        self.history = []

        with threadpool_limits(limits=self.threads):

            for epoch in range(1, self.max_epochs + 1):

                self.model.partial_fit(
                    training,
                    training,
                )

                reconstruction = self.model.predict(holdout)

                loss = float(
                    np.mean(
                        (holdout - reconstruction) ** 2
                    )
                )

                if not np.isfinite(loss):
                    raise RuntimeError("Nonfinite reconstruction loss")

                self.history.append({
                    "epoch": epoch,
                    "training_loss": float(self.model.loss_),
                    "validation_reconstruction_mse": loss,
                })

                print(
                    f"Epoch {epoch:02d}: "
                    f"normal holdout MSE={loss:.6f}",
                    flush=True,
                )

                if loss < best_loss - 1e-6:

                    best_loss = loss

                    best_weights = (
                        [w.copy() for w in self.model.coefs_],
                        [b.copy() for b in self.model.intercepts_],
                    )

                    stale = 0

                else:

                    stale += 1

                if stale >= self.patience:
                    break

        if best_weights is None:
            raise RuntimeError("Autoencoder training failed")

        self.model.coefs_, self.model.intercepts_ = best_weights

        return self

    def reconstruct(self, X):

        if self.dimension is None:
            raise RuntimeError("Autoencoder not fitted")

        X = self.prepare(X)

        with threadpool_limits(limits=self.threads):

            return self.model.predict(X)

    def score(self, X):

        X = validate_matrix(X, self.dimension)

        reconstruction = self.reconstruct(X)

        return np.mean(
            (X.astype(np.float64) - reconstruction) ** 2,
            axis=1,
        )


class ScoreNormalizer:

    def __init__(self):

        self.reference = None

    def fit(self, scores):

        scores = np.asarray(scores, dtype=np.float64)

        if scores.ndim != 1 or len(scores) == 0:
            raise ValueError("Invalid reference scores")

        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")

        self.reference = np.sort(scores)

        return self

    def transform(self, scores):

        if self.reference is None:
            raise RuntimeError("Normalizer not fitted")

        scores = np.asarray(scores, dtype=np.float64)

        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")

        return np.searchsorted(
            self.reference,
            scores,
            side="right",
        ) / len(self.reference)


class AnomalyThresholdOptimizer:

    def optimize(self, labels, scores):

        labels = np.asarray(labels)
        scores = np.asarray(scores, dtype=np.float64)

        if labels.ndim != 1 or scores.ndim != 1:
            raise ValueError("Expected one-dimensional inputs")

        if len(labels) != len(scores):
            raise ValueError("Input length mismatch")

        if set(labels) != {0, 1}:
            raise ValueError("Both classes required")

        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")

        thresholds = np.unique(
            np.concatenate([
                np.quantile(scores, np.linspace(0, 1, 201)),
                [np.nextafter(scores.max(), np.inf)],
            ])
        )

        results = []

        for threshold in thresholds:

            predictions = (
                scores >= threshold
            ).astype(np.int8)

            results.append({
                "threshold": float(threshold),
                "f1_macro": float(
                    f1_score(
                        labels,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "false_positive_rate": float(
                    np.mean(predictions[labels == 0] == 1)
                ),
                "false_negative_rate": float(
                    np.mean(predictions[labels == 1] == 0)
                ),
            })

        results.sort(
            key=lambda item: (
                -item["f1_macro"],
                item["false_positive_rate"],
                item["threshold"],
            )
        )

        return results[0], results


class HybridAnomalyDetector:

    def __init__(
        self,
        isolation_forest,
        autoencoder,
        isolation_normalizer,
        autoencoder_normalizer,
        weight=0.5,
        threshold=0.95,
    ):

        if not 0 <= weight <= 1:
            raise ValueError("Invalid hybrid weight")

        if not np.isfinite(threshold):
            raise ValueError("Invalid threshold")

        self.isolation_forest = isolation_forest
        self.autoencoder = autoencoder
        self.isolation_normalizer = isolation_normalizer
        self.autoencoder_normalizer = autoencoder_normalizer
        self.weight = weight
        self.threshold = threshold

    def score_components(self, X):

        isolation_scores = self.isolation_normalizer.transform(
            self.isolation_forest.score(X)
        )

        autoencoder_scores = self.autoencoder_normalizer.transform(
            self.autoencoder.score(X)
        )

        return isolation_scores, autoencoder_scores

    def score(self, X):

        isolation_scores, autoencoder_scores = self.score_components(X)

        return (
            self.weight * isolation_scores
            + (1 - self.weight) * autoencoder_scores
        )

    def predict(self, X):

        scores = self.score(X)

        predictions = (
            scores >= self.threshold
        ).astype(np.int8)

        return predictions, scores

    def benchmark(self, X, batch_size=1024, repetitions=20):

        if batch_size < 1 or repetitions < 1:
            raise ValueError("Invalid benchmark configuration")

        batch = validate_matrix(X)[:batch_size]

        self.predict(batch)

        measurements = []

        for _ in range(repetitions):

            started = time.perf_counter()

            self.predict(batch)

            measurements.append(
                (time.perf_counter() - started) * 1000
            )

        median = float(np.median(measurements))

        return {
            "batch_size": len(batch),
            "repetitions": repetitions,
            "median_ms": median,
            "p95_ms": float(np.percentile(measurements, 95)),
            "records_per_second": len(batch) * 1000 / median,
            "amortized_latency_us": median * 1000 / len(batch),
        }
