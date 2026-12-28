
import numpy as np
import pandas as pd
import pytest

from cyberlytics.models.intrusion.factory import (
    MODEL_NAMES,
    build_model,
    build_pipeline,
)

from cyberlytics.models.intrusion.metrics import (
    ClassificationMetrics,
)

from cyberlytics.models.intrusion.dataset import (
    IntrusionDataset,
)

from cyberlytics.models.intrusion.preprocessor import (
    build_preprocessor,
)

from cyberlytics.ingestion.unsw_nb15 import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
)


@pytest.fixture
def synthetic_data():

    rng = np.random.default_rng(42)

    frame = pd.DataFrame({
        column: rng.normal(size=100)
        for column in NUMERICAL_FEATURES
    })

    for column in CATEGORICAL_FEATURES:

        frame[column] = rng.choice(
            ["a", "b"],
            size=100,
        )

    labels = (
        frame["dur"] > 0
    ).astype(int).to_numpy()

    return frame, labels


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_factory(name):

    model = build_model(name)

    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


def test_invalid_model():

    with pytest.raises(ValueError):

        build_model("invalid")


def test_preprocessor(synthetic_data):

    features, _ = synthetic_data

    result = build_preprocessor().fit_transform(
        features
    )

    assert result.shape[0] == 100


def test_unknown_category(synthetic_data):

    features, _ = synthetic_data

    preprocessor = build_preprocessor()

    preprocessor.fit(features)

    unseen = features.head(5).copy()

    unseen["proto"] = "unknown"

    result = preprocessor.transform(unseen)

    assert result.shape[0] == 5


def test_logistic_pipeline(synthetic_data):

    features, labels = synthetic_data

    pipeline = build_pipeline(
        "logistic_regression"
    )

    pipeline.fit(features, labels)

    predictions = pipeline.predict(features)

    assert len(predictions) == len(labels)


def test_dense_pipeline(synthetic_data):

    features, _ = synthetic_data

    pipeline = build_preprocessor(
        sparse_output=False
    )

    result = pipeline.fit_transform(features)

    assert isinstance(result, np.ndarray)


def test_perfect_classification():

    result = ClassificationMetrics().evaluate(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
    )

    assert result["accuracy"] == 1.0
    assert result["f1_macro"] == 1.0


def test_false_positive_rate():

    result = ClassificationMetrics().evaluate(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
    )

    assert result["false_positive_rate"] == 0.5


def test_false_negative_rate():

    result = ClassificationMetrics().evaluate(
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    )

    assert result["false_negative_rate"] == 0.5


def test_roc_auc():

    result = ClassificationMetrics().evaluate(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert result["roc_auc"] == 1.0


def test_multiclass_metrics():

    result = ClassificationMetrics().evaluate(
        ["Normal", "DoS", "Generic"],
        ["Normal", "DoS", "Generic"],
    )

    assert result["f1_macro"] == 1.0


def test_feature_exclusion():

    assert "id" not in FEATURE_COLUMNS
    assert "label" not in FEATURE_COLUMNS
    assert "attack_cat" not in FEATURE_COLUMNS


def test_invalid_dataset_split():

    dataset = IntrusionDataset(None)

    with pytest.raises(ValueError):

        dataset.load("invalid")
