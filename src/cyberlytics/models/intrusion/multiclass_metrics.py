
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from sklearn.preprocessing import label_binarize

from cyberlytics.models.intrusion.metrics import (
    ClassificationMetrics,
)


class MulticlassMetrics:

    def evaluate(
        self,
        y_true,
        y_pred,
        probabilities,
        classes,
    ):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        classes = np.asarray(classes)
        probabilities = np.asarray(probabilities)

        if probabilities.shape != (
            len(y_true),
            len(classes),
        ):
            raise ValueError("Invalid probability shape")

        if not np.isfinite(probabilities).all():
            raise ValueError("Nonfinite probabilities")

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError("Invalid probabilities")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
        ):
            raise ValueError("Invalid probability sums")

        if len(classes) < 3:
            raise ValueError("Multiclass targets required")

        if len(np.unique(classes)) != len(classes):
            raise ValueError("Duplicate classes")

        if not set(y_true).issubset(set(classes)):
            raise ValueError("Unknown true class")

        if not set(y_pred).issubset(set(classes)):
            raise ValueError("Unknown predicted class")

        result = ClassificationMetrics().evaluate(
            y_true,
            y_pred,
        )

        encoded = label_binarize(
            y_true,
            classes=classes,
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=classes,
                zero_division=0,
            )
        )

        per_class = []

        for index, name in enumerate(classes):

            target = encoded[:, index]

            auc = None
            ap = None

            if len(np.unique(target)) == 2:

                auc = float(
                    roc_auc_score(
                        target,
                        probabilities[:, index],
                    )
                )

                ap = float(
                    average_precision_score(
                        target,
                        probabilities[:, index],
                    )
                )

            per_class.append({
                "class": str(name),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "roc_auc": auc,
                "average_precision": ap,
            })

        valid_auc = [
            row["roc_auc"]
            for row in per_class
            if row["roc_auc"] is not None
        ]

        valid_ap = [
            row["average_precision"]
            for row in per_class
            if row["average_precision"] is not None
        ]

        order = np.argsort(classes)

        result.update({
            "roc_auc_macro_ovr": (
                float(np.mean(valid_auc))
                if valid_auc else None
            ),
            "average_precision_macro": (
                float(np.mean(valid_ap))
                if valid_ap else None
            ),
            "top_3_accuracy": (
                float(
                    top_k_accuracy_score(
                        y_true,
                        probabilities[:, order],
                        k=3,
                        labels=classes[order],
                    )
                )
                if len(classes) > 3 else None
            ),
            "per_class": per_class,
        })

        return result
