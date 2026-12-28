
import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier

from cyberlytics.models.schema import (
    ModelSpecification,
)

from cyberlytics.models.prediction import (
    PredictionService,
)


FEATURES = [
    f"feature_{index}"
    for index in range(30)
]


class TestRegistry:

    __test__ = False

    def __init__(self, model, specification):

        self.model = model
        self.specification = specification

    def get(self, model_id):

        if model_id != self.specification.model_id:

            raise KeyError(model_id)

        return self.specification

    def load(self, model_id):

        self.get(model_id)

        return self.model


@pytest.fixture
def sample():

    X = np.zeros(
        (20, 30),
        dtype=np.float32,
    )

    y = np.array([0, 1] * 10)

    model = DummyClassifier(
        strategy="prior"
    ).fit(X, y)

    specification = ModelSpecification(
        model_id="phishing",
        model_name="dummy",
        dataset_id="synthetic",
        task="binary_classification",
        relative_path="models/sample.joblib",
        sha256="a" * 64,
        feature_count=30,
        feature_columns=FEATURES,
        decision_threshold=0.6,
        test_metrics={},
        test_report="reports/sample.json",
    )

    registry = TestRegistry(
        model,
        specification,
    )

    return X, registry


def test_binary_prediction(sample):

    X, registry = sample

    result = PredictionService(
        registry
    ).predict("phishing", X)

    assert result["records"] == 20

    assert result["predictions"] == [0] * 20


def test_probability_normalization(sample):

    X, registry = sample

    result = PredictionService(
        registry
    ).predict("phishing", X)

    assert np.allclose(
        np.asarray(
            result["probabilities"]
        ).sum(axis=1),
        1,
    )


def test_named_features(sample):

    X, registry = sample

    frame = pd.DataFrame(
        X,
        columns=FEATURES,
    )

    result = PredictionService(
        registry
    ).predict(
        "phishing",
        frame[list(reversed(FEATURES))],
    )

    assert result["records"] == 20


def test_invalid_dimensions(sample):

    X, registry = sample

    with pytest.raises(ValueError):

        PredictionService(registry).predict(
            "phishing",
            X[:, :10],
        )


def test_empty_input(sample):

    X, registry = sample

    with pytest.raises(ValueError):

        PredictionService(registry).predict(
            "phishing",
            X[:0],
        )


def test_nonfinite_input(sample):

    X, registry = sample

    X[0, 0] = np.nan

    with pytest.raises(ValueError):

        PredictionService(registry).predict(
            "phishing",
            X,
        )


def test_unknown_model(sample):

    X, registry = sample

    with pytest.raises(KeyError):

        PredictionService(registry).predict(
            "unknown",
            X,
        )


def test_invalid_threads(sample):

    _, registry = sample

    with pytest.raises(ValueError):

        PredictionService(
            registry,
            threads=0,
        )


def test_invalid_dataframe_schema(sample):

    X, registry = sample

    frame = pd.DataFrame(
        X,
        columns=FEATURES,
    )

    with pytest.raises(ValueError):

        PredictionService(registry).predict(
            "phishing",
            frame.drop(columns=[FEATURES[0]]),
        )


def test_multiclass_prediction():

    X = pd.DataFrame(
        np.zeros((30, 30)),
        columns=FEATURES,
    )

    y = np.array(
        ["Normal", "DoS", "Generic"] * 10
    )

    model = DummyClassifier(
        strategy="prior"
    ).fit(X, y)

    specification = ModelSpecification(
        model_id="intrusion_multiclass",
        model_name="dummy",
        dataset_id="synthetic",
        task="multiclass_classification",
        relative_path="models/sample.joblib",
        sha256="a" * 64,
        feature_count=30,
        feature_columns=FEATURES,
        decision_threshold=None,
        test_metrics={},
        test_report="reports/sample.json",
    )

    registry = TestRegistry(
        model,
        specification,
    )

    result = PredictionService(
        registry
    ).predict(
        "intrusion_multiclass",
        X,
    )

    assert len(result["predictions"]) == 30

    assert len(result["classes"]) == 3

    assert result["decision_threshold"] is None
