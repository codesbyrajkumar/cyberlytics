
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)


class ClassificationMetrics:

    def evaluate(
        self,
        y_true,
        y_pred,
        probabilities=None,
    ):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        labels = np.unique(
            np.concatenate([y_true, y_pred])
        )

        result = {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_true, y_pred)
            ),
            "precision_macro": float(
                precision_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_macro": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_weighted": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "labels": labels.tolist(),
            "confusion_matrix": confusion_matrix(
                y_true,
                y_pred,
                labels=labels,
            ).tolist(),
            "classification_report": classification_report(
                y_true,
                y_pred,
                output_dict=True,
                zero_division=0,
            ),
        }

        if set(labels.tolist()) == {0, 1}:

            tn, fp, fn, tp = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1],
            ).ravel()

            result.update({
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
                "false_positive_rate": (
                    float(fp / (fp + tn))
                    if fp + tn else None
                ),
                "false_negative_rate": (
                    float(fn / (fn + tp))
                    if fn + tp else None
                ),
            })

            if (
                probabilities is not None
                and len(np.unique(y_true)) == 2
            ):

                result["roc_auc"] = float(
                    roc_auc_score(
                        y_true,
                        probabilities,
                    )
                )

                result["average_precision"] = float(
                    average_precision_score(
                        y_true,
                        probabilities,
                    )
                )

        return result
