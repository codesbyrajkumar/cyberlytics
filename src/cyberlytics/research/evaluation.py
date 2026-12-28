
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)


def evaluate_predictions(
    y_true,
    y_pred,
    classes,
    scores=None,
):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.asarray(classes)

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Invalid evaluation data")

    if not np.isin(y_true, classes).all():
        raise ValueError("Unknown ground-truth class")

    if not np.isin(y_pred, classes).all():
        raise ValueError("Unknown predicted class")

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=classes,
            zero_division=0,
        )
    )

    result = {
        "records": int(len(y_true)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "confusion_matrix": matrix.tolist(),
        "classes": classes.tolist(),
        "class_metrics": {
            str(label): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(classes)
        },
        "roc_auc": None,
        "average_precision": None,
    }

    if len(classes) == 2:

        tn, fp, fn, tp = matrix.ravel()

        result["false_positive_rate"] = (
            float(fp / (fp + tn))
            if fp + tn else None
        )

        result["false_negative_rate"] = (
            float(fn / (fn + tp))
            if fn + tp else None
        )

    if scores is not None:

        scores = np.asarray(scores)

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores")

        indicators = (
            y_true[:, None] == classes[None, :]
        ).astype(int)

        if len(classes) == 2:

            positive = (
                scores[:, 1]
                if scores.ndim == 2
                else scores
            )

            if len(np.unique(y_true)) == 2:
                result["roc_auc"] = float(
                    roc_auc_score(
                        indicators[:, 1],
                        positive,
                    )
                )

                result["average_precision"] = float(
                    average_precision_score(
                        indicators[:, 1],
                        positive,
                    )
                )

        elif (support > 0).all():

            result["roc_auc"] = float(
                roc_auc_score(
                    indicators,
                    scores,
                    average="macro",
                )
            )

            result["average_precision"] = float(
                average_precision_score(
                    indicators,
                    scores,
                    average="macro",
                )
            )

    return result


def confidence_intervals(
    matrix,
    repetitions=1000,
    seed=42,
):

    matrix = np.asarray(matrix, dtype=np.int64)

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or (matrix < 0).any()
        or matrix.sum() == 0
        or repetitions < 1
    ):
        raise ValueError("Invalid confusion matrix")

    rng = np.random.default_rng(seed)

    samples = np.zeros(
        (repetitions, *matrix.shape),
        dtype=np.int64,
    )

    support = matrix.sum(axis=1)

    for i, count in enumerate(support):

        if count:
            samples[:, i, :] = rng.multinomial(
                int(count),
                matrix[i] / count,
                size=repetitions,
            )

    tp = np.diagonal(
        samples,
        axis1=1,
        axis2=2,
    )

    actual = samples.sum(axis=2)
    predicted = samples.sum(axis=1)

    recall = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp, dtype=float),
        where=actual != 0,
    )

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros_like(tp, dtype=float),
        where=(actual + predicted) != 0,
    )

    values = {
        "accuracy": (
            tp.sum(axis=1) / matrix.sum()
        ),
        "balanced_accuracy": (
            recall[:, support > 0].mean(axis=1)
        ),
        "f1_macro": f1.mean(axis=1),
    }

    return {
        name: {
            "lower": float(np.quantile(value, 0.025)),
            "upper": float(np.quantile(value, 0.975)),
            "confidence_level": 0.95,
        }
        for name, value in values.items()
    }
