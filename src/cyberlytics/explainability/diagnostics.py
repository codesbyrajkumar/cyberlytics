
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, log_loss


def predict_labels(model, features, threshold=None):

    probabilities = model.predict_proba(features)
    classes = np.asarray(model.classes_)

    if len(classes) == 2 and threshold is not None:
        return np.where(
            probabilities[:, 1] >= threshold,
            classes[1],
            classes[0],
        )

    return classes[np.argmax(probabilities, axis=1)]


def native_importance(model, feature_names=None):

    classifier = getattr(
        model, "named_steps", {}
    ).get("classifier", model)

    if hasattr(classifier, "feature_importances_"):

        values = np.abs(classifier.feature_importances_)
        method = "tree_feature_importance"

    elif hasattr(classifier, "coef_"):

        values = np.mean(
            np.abs(np.atleast_2d(classifier.coef_)),
            axis=0,
        )

        method = "absolute_coefficients"

    else:
        return {
            "available": False,
            "method": None,
            "features": [],
        }

    if feature_names is None:
        feature_names = [
            f"feature_{i}" for i in range(len(values))
        ]

    if len(feature_names) != len(values):
        raise ValueError("Feature name count mismatch")

    total = float(np.sum(values))

    normalized = values / total if total > 0 else values

    records = [
        {
            "feature": str(name),
            "importance": float(value),
        }
        for name, value in zip(feature_names, normalized)
    ]

    records.sort(
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "available": True,
        "method": method,
        "features": records,
    }


def grouped_permutation_importance(
    model,
    features,
    target,
    groups,
    threshold=None,
    repeats=2,
    max_samples=512,
    seed=42,
):

    if repeats < 1 or max_samples < 2:
        raise ValueError("Invalid experiment configuration")

    rng = np.random.default_rng(seed)

    target = np.asarray(target)

    if len(features) != len(target) or len(target) < 2:
        raise ValueError("Invalid evaluation dataset")

    indices = rng.choice(
        len(features),
        size=min(len(features), max_samples),
        replace=False,
    )

    is_dataframe = isinstance(features, pd.DataFrame)

    X = (
        features.iloc[indices].copy()
        if is_dataframe
        else np.asarray(features)[indices].copy()
    )

    y = target[indices]

    baseline = f1_score(
        y,
        predict_labels(model, X, threshold),
        average="macro",
        zero_division=0,
    )

    results = []

    for name, columns in groups.items():

        columns = list(columns)

        if not columns or any(
            i < 0 or i >= X.shape[1] for i in columns
        ):
            raise ValueError(f"Invalid feature group: {name}")

        differences = []

        for _ in range(repeats):

            shuffled = X.copy()
            permutation = rng.permutation(len(X))

            if is_dataframe:

                for column in columns:
                    shuffled.iloc[:, column] = (
                        X.iloc[permutation, column].to_numpy()
                    )

            else:
                shuffled[:, columns] = X[permutation][:, columns]

            score = f1_score(
                y,
                predict_labels(model, shuffled, threshold),
                average="macro",
                zero_division=0,
            )

            differences.append(float(baseline - score))

        results.append({
            "feature_group": str(name),
            "importance_mean": float(np.mean(differences)),
            "importance_std": float(np.std(differences)),
        })

    results.sort(
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    return {
        "baseline_f1_macro": float(baseline),
        "samples": len(X),
        "repeats": repeats,
        "importance": results,
    }


def calibration_report(model, features, target, bins=10):

    if bins < 2 or len(target) == 0:
        raise ValueError("Invalid calibration configuration")

    probabilities = np.asarray(
        model.predict_proba(features),
        dtype=float,
    )

    classes = np.asarray(model.classes_)
    target = np.asarray(target)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities")

    if not np.isin(target, classes).all():
        raise ValueError("Unknown target class")

    if len(classes) == 2:

        confidence = probabilities[:, 1]
        observed = (target == classes[1]).astype(float)

        calibration_type = "binary_positive_class"

    else:

        predicted = np.argmax(probabilities, axis=1)
        confidence = np.max(probabilities, axis=1)

        observed = (
            classes[predicted] == target
        ).astype(float)

        calibration_type = "multiclass_top_label"

    boundaries = np.linspace(0, 1, bins + 1)

    ece = 0.0
    records = []

    for index in range(bins):

        lower = boundaries[index]
        upper = boundaries[index + 1]

        selected = (
            (confidence >= lower)
            & (
                (confidence <= upper)
                if index == bins - 1
                else (confidence < upper)
            )
        )

        count = int(selected.sum())

        if count == 0:
            continue

        mean_confidence = float(
            confidence[selected].mean()
        )

        observed_frequency = float(
            observed[selected].mean()
        )

        gap = abs(mean_confidence - observed_frequency)

        ece += count / len(target) * gap

        records.append({
            "lower": float(lower),
            "upper": float(upper),
            "count": count,
            "mean_confidence": mean_confidence,
            "observed_frequency": observed_frequency,
        })

    one_hot = (
        target[:, None] == classes[None, :]
    ).astype(float)

    brier = (
        np.mean((confidence - observed) ** 2)
        if len(classes) == 2
        else np.mean(
            np.sum((probabilities - one_hot) ** 2, axis=1)
        )
    )

    return {
        "calibration_type": calibration_type,
        "samples": len(target),
        "expected_calibration_error": float(ece),
        "brier_score": float(brier),
        "log_loss": float(
            log_loss(target, probabilities, labels=classes)
        ),
        "reliability_curve": records,
    }
