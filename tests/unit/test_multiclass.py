
import numpy as np
import pytest

from cyberlytics.models.intrusion.multiclass_metrics import (
    MulticlassMetrics,
)


@pytest.fixture
def data():

    labels = np.array([
        "DoS",
        "Generic",
        "Normal",
        "DoS",
        "Generic",
        "Normal",
    ])

    classes = np.array([
        "DoS",
        "Generic",
        "Normal",
    ])

    probabilities = np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
    ])

    return labels, probabilities, classes


def evaluate(data):

    labels, probabilities, classes = data

    return MulticlassMetrics().evaluate(
        labels,
        labels,
        probabilities,
        classes,
    )


def test_perfect_accuracy(data):

    assert evaluate(data)["accuracy"] == 1.0


def test_perfect_macro_f1(data):

    assert evaluate(data)["f1_macro"] == 1.0


def test_perfect_weighted_f1(data):

    assert evaluate(data)["f1_weighted"] == 1.0


def test_multiclass_auc(data):

    assert evaluate(data)["roc_auc_macro_ovr"] == 1.0


def test_multiclass_average_precision(data):

    assert evaluate(data)["average_precision_macro"] == 1.0


def test_per_class_count(data):

    assert len(evaluate(data)["per_class"]) == 3


def test_per_class_support(data):

    result = evaluate(data)

    assert sum(
        row["support"]
        for row in result["per_class"]
    ) == 6


def test_top_three_accuracy(data):

    assert evaluate(data)["top_3_accuracy"] is None


def test_invalid_probability_shape(data):

    labels, probabilities, classes = data

    with pytest.raises(ValueError):

        MulticlassMetrics().evaluate(
            labels,
            labels,
            probabilities[:, :2],
            classes,
        )


def test_nonfinite_probability(data):

    labels, probabilities, classes = data

    probabilities[0, 0] = np.nan

    with pytest.raises(ValueError):

        MulticlassMetrics().evaluate(
            labels,
            labels,
            probabilities,
            classes,
        )


def test_invalid_probability_sum(data):

    labels, probabilities, classes = data

    probabilities[0] = [0.1, 0.1, 0.1]

    with pytest.raises(ValueError):

        MulticlassMetrics().evaluate(
            labels,
            labels,
            probabilities,
            classes,
        )


def test_unknown_prediction(data):

    labels, probabilities, classes = data

    predictions = labels.astype(object)
    predictions[0] = "Unknown"

    with pytest.raises(ValueError):

        MulticlassMetrics().evaluate(
            labels,
            predictions,
            probabilities,
            classes,
        )


def test_probability_class_alignment(data):

    labels, probabilities, classes = data

    result = MulticlassMetrics().evaluate(
        labels,
        labels,
        probabilities[:, ::-1],
        classes[::-1],
    )

    assert result["roc_auc_macro_ovr"] == 1.0


def test_duplicate_classes(data):

    labels, probabilities, classes = data

    with pytest.raises(ValueError):

        MulticlassMetrics().evaluate(
            labels,
            labels,
            probabilities,
            ["DoS", "DoS", "Normal"],
        )


def test_missing_true_class(data):

    labels, probabilities, classes = data

    mask = labels != "Generic"

    result = MulticlassMetrics().evaluate(
        labels[mask],
        labels[mask],
        probabilities[mask],
        classes,
    )

    missing = next(
        row
        for row in result["per_class"]
        if row["class"] == "Generic"
    )

    assert missing["support"] == 0
    assert missing["roc_auc"] is None
