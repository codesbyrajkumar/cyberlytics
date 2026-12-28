
import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier

from cyberlytics.models.phishing.tuning import (
    PhishingOptimizer,
    SEARCH_SPACES,
)

from cyberlytics.models.phishing.inference import (
    PhishingInferenceEngine,
)


FEATURES = [
    f"feature_{index}"
    for index in range(30)
]


@pytest.fixture
def sample():

    rng = np.random.default_rng(42)

    X = rng.integers(
        -1,
        2,
        size=(100, 30),
    ).astype(np.float32)

    y = np.array([0, 1] * 50)

    model = DummyClassifier(
        strategy="prior"
    ).fit(X, y)

    return X, y, model


def test_search_spaces():

    assert len(SEARCH_SPACES) == 4


def test_invalid_model(sample):

    X, y, _ = sample

    with pytest.raises(ValueError):

        PhishingOptimizer().optimize(
            "unknown",
            X,
            y,
        )


def test_invalid_iterations(sample):

    X, y, _ = sample

    with pytest.raises(ValueError):

        PhishingOptimizer().optimize(
            "extra_trees",
            X,
            y,
            iterations=0,
        )


def test_invalid_folds(sample):

    X, y, _ = sample

    with pytest.raises(ValueError):

        PhishingOptimizer().optimize(
            "extra_trees",
            X,
            y,
            folds=1,
        )


def test_small_optimization(sample):

    X, y, _ = sample

    model, report = PhishingOptimizer().optimize(
        "logistic_regression",
        X,
        y,
        iterations=1,
        folds=2,
    )

    assert 0 <= report["best_cv_f1_macro"] <= 1
    assert model.predict(X).shape == (100,)


def test_prediction_shapes(sample):

    X, _, model = sample

    predictions, probabilities = PhishingInferenceEngine(
        model,
        FEATURES,
    ).predict(X)

    assert predictions.shape == (100,)
    assert probabilities.shape == (100,)


def test_probability_range(sample):

    X, _, model = sample

    _, probabilities = PhishingInferenceEngine(
        model,
        FEATURES,
    ).predict(X)

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_threshold_behavior(sample):

    X, _, model = sample

    low, _ = PhishingInferenceEngine(
        model,
        FEATURES,
        threshold=0.4,
    ).predict(X)

    high, _ = PhishingInferenceEngine(
        model,
        FEATURES,
        threshold=0.6,
    ).predict(X)

    assert np.all(low == 1)
    assert np.all(high == 0)


def test_invalid_threshold(sample):

    _, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
            threshold=1.5,
        )


def test_invalid_threads(sample):

    _, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
            threads=0,
        )


def test_invalid_feature_count(sample):

    _, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES[:10],
        )


def test_duplicate_feature_names(sample):

    _, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            [FEATURES[0]] * 30,
        )


def test_target_leakage(sample):

    _, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES[:29] + ["label"],
        )


def test_invalid_dimensions(sample):

    X, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
        ).predict(X[:, :10])


def test_empty_features(sample):

    X, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
        ).predict(X[:0])


def test_nonfinite_features(sample):

    X, _, model = sample

    X[0, 0] = np.nan

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
        ).predict(X)


def test_dataframe_column_order(sample):

    X, _, model = sample

    frame = pd.DataFrame(
        X,
        columns=FEATURES,
    )

    engine = PhishingInferenceEngine(
        model,
        FEATURES,
    )

    reordered = frame[
        list(reversed(FEATURES))
    ]

    assert np.array_equal(
        engine.prepare(reordered),
        X,
    )


def test_dataframe_schema(sample):

    X, _, model = sample

    frame = pd.DataFrame(
        X,
        columns=FEATURES,
    )

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
        ).predict(
            frame.drop(columns=[FEATURES[0]])
        )


def test_benchmark(sample):

    X, _, model = sample

    result = PhishingInferenceEngine(
        model,
        FEATURES,
    ).benchmark(
        X,
        batch_size=32,
        repetitions=3,
    )

    assert result["batch_size"] == 32
    assert result["median_ms"] > 0
    assert result["records_per_second"] > 0


def test_invalid_benchmark(sample):

    X, _, model = sample

    with pytest.raises(ValueError):

        PhishingInferenceEngine(
            model,
            FEATURES,
        ).benchmark(
            X,
            batch_size=0,
        )
