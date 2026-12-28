
import numpy as np
import pytest

from cyberlytics.models.intrusion.threshold import (
    ThresholdOptimizer,
)

from cyberlytics.models.intrusion.tuning import (
    HyperparameterOptimizer,
    SEARCH_SPACES,
)


def test_threshold_perfect_classification():

    best, _ = ThresholdOptimizer().optimize(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert best["f1_macro"] == 1.0


def test_threshold_result_count():

    _, results = ThresholdOptimizer().optimize(
        [0, 1],
        [0.1, 0.9],
    )

    assert len(results) == 91


def test_threshold_custom_grid():

    _, results = ThresholdOptimizer().optimize(
        [0, 1],
        [0.1, 0.9],
        thresholds=[0.3, 0.5, 0.7],
    )

    assert len(results) == 3


def test_threshold_length_mismatch():

    with pytest.raises(ValueError):

        ThresholdOptimizer().optimize(
            [0, 1],
            [0.5],
        )


def test_threshold_single_class():

    with pytest.raises(ValueError):

        ThresholdOptimizer().optimize(
            [1, 1],
            [0.5, 0.8],
        )


def test_threshold_invalid_probability():

    with pytest.raises(ValueError):

        ThresholdOptimizer().optimize(
            [0, 1],
            [-0.1, 1.2],
        )


def test_threshold_nonfinite_probability():

    with pytest.raises(ValueError):

        ThresholdOptimizer().optimize(
            [0, 1],
            [np.nan, 0.8],
        )


def test_threshold_false_positive_rate():

    best, _ = ThresholdOptimizer().optimize(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.9, 0.9],
        thresholds=[0.5],
    )

    assert best["false_positive_rate"] == 0.5


def test_threshold_false_negative_rate():

    best, _ = ThresholdOptimizer().optimize(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.3, 0.9],
        thresholds=[0.5],
    )

    assert best["false_negative_rate"] == 0.5


def test_invalid_threshold_grid():

    with pytest.raises(ValueError):

        ThresholdOptimizer().optimize(
            [0, 1],
            [0.1, 0.9],
            thresholds=[-0.5],
        )


def test_search_space_count():

    assert len(SEARCH_SPACES) == 6


def test_unsupported_tuning_model():

    with pytest.raises(ValueError):

        HyperparameterOptimizer().optimize(
            "dummy",
            None,
            None,
        )


def test_invalid_search_iterations():

    with pytest.raises(ValueError):

        HyperparameterOptimizer().optimize(
            "random_forest",
            None,
            None,
            iterations=0,
        )


def test_invalid_search_folds():

    with pytest.raises(ValueError):

        HyperparameterOptimizer().optimize(
            "random_forest",
            None,
            None,
            folds=1,
        )
