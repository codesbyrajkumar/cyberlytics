
import numpy as np
import pytest

from cyberlytics.research.evaluation import (
    evaluate_predictions,
    confidence_intervals,
)


def test_perfect_prediction():

    result = evaluate_predictions(
        [0, 1, 0, 1],
        [0, 1, 0, 1],
        [0, 1],
        [0.1, 0.9, 0.2, 0.8],
    )

    assert result["accuracy"] == 1
    assert result["f1_macro"] == 1
    assert result["mcc"] == 1
    assert result["roc_auc"] == 1


def test_invalid_length():

    with pytest.raises(ValueError):

        evaluate_predictions(
            [0, 1],
            [0],
            [0, 1],
        )


def test_unknown_label():

    with pytest.raises(ValueError):

        evaluate_predictions(
            [0, 2],
            [0, 1],
            [0, 1],
        )


def test_error_rates():

    result = evaluate_predictions(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0, 1],
    )

    assert result["false_positive_rate"] == 0.5
    assert result["false_negative_rate"] == 0.5


def test_multiclass():

    result = evaluate_predictions(
        [0, 1, 2],
        [0, 1, 2],
        [0, 1, 2],
        np.eye(3),
    )

    assert result["accuracy"] == 1
    assert result["roc_auc"] == 1


def test_bootstrap_perfect():

    intervals = confidence_intervals(
        [[100, 0], [0, 100]]
    )

    assert intervals["accuracy"]["lower"] == 1
    assert intervals["accuracy"]["upper"] == 1


def test_bootstrap_reproducibility():

    matrix = [[90, 10], [15, 85]]

    assert confidence_intervals(
        matrix, seed=42
    ) == confidence_intervals(
        matrix, seed=42
    )


def test_bootstrap_bounds():

    intervals = confidence_intervals(
        [[90, 10], [15, 85]]
    )

    for interval in intervals.values():

        assert 0 <= interval["lower"] <= 1
        assert 0 <= interval["upper"] <= 1
        assert interval["lower"] <= interval["upper"]


def test_invalid_bootstrap():

    with pytest.raises(ValueError):
        confidence_intervals([[0, 0], [0, 0]])


def test_baseline_metrics():

    result = evaluate_predictions(
        [0, 0, 1, 1],
        [0, 0, 0, 0],
        [0, 1],
    )

    assert result["accuracy"] == 0.5
    assert result["roc_auc"] is None
    assert result["mcc"] == 0
