
import numpy as np

from sklearn.metrics import (
    f1_score,
    confusion_matrix,
)


class ThresholdOptimizer:

    def optimize(
        self,
        labels,
        probabilities,
        thresholds=None,
    ):

        labels = np.asarray(labels)
        probabilities = np.asarray(probabilities)

        if labels.ndim != 1 or probabilities.ndim != 1:
            raise ValueError("Expected one-dimensional arrays")

        if len(labels) != len(probabilities):
            raise ValueError("Input length mismatch")

        if set(np.unique(labels)) != {0, 1}:
            raise ValueError("Both binary classes required")

        if not np.isfinite(probabilities).all():
            raise ValueError("Nonfinite probabilities")

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError("Invalid probabilities")

        if thresholds is None:

            thresholds = np.linspace(
                0.05,
                0.95,
                91,
            )

        thresholds = np.asarray(
            thresholds,
            dtype=float,
        )

        if (
            thresholds.ndim != 1
            or len(thresholds) == 0
            or not np.isfinite(thresholds).all()
            or (thresholds < 0).any()
            or (thresholds > 1).any()
        ):
            raise ValueError("Invalid thresholds")

        results = []

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                labels,
                predictions,
                labels=[0, 1],
            ).ravel()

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
                    fp / (fp + tn)
                ),
                "false_negative_rate": float(
                    fn / (fn + tp)
                ),
                "attack_recall": float(
                    tp / (tp + fn)
                ),
            })

        best = sorted(
            results,
            key=lambda row: (
                -row["f1_macro"],
                row["false_positive_rate"],
                abs(row["threshold"] - 0.5),
            ),
        )[0]

        return best, results
