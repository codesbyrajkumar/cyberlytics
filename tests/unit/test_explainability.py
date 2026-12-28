
import numpy as np
import pytest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cyberlytics.explainability.diagnostics import (
    predict_labels,
    native_importance,
    grouped_permutation_importance,
    calibration_report,
)

from cyberlytics.explainability.shap_engine import (
    ShapExplanationEngine,
)


@pytest.fixture
def trained_model():

    X, y = make_classification(
        n_samples=150,
        n_features=6,
        random_state=42,
    )

    model = LogisticRegression(max_iter=200).fit(X, y)

    return model, X, y


def test_prediction_shape(trained_model):

    model, X, y = trained_model

    assert predict_labels(model, X).shape == y.shape


def test_threshold(trained_model):

    model, X, y = trained_model

    predictions = predict_labels(model, X, threshold=0.9)

    expected = np.where(
        model.predict_proba(X)[:, 1] >= 0.9,
        model.classes_[1],
        model.classes_[0],
    )

    assert np.array_equal(predictions, expected)


def test_native_importance(trained_model):

    model, X, _ = trained_model

    result = native_importance(model)

    assert result["available"]
    assert len(result["features"]) == X.shape[1]


def test_normalized_importance(trained_model):

    model, _, _ = trained_model

    result = native_importance(model)

    total = sum(
        item["importance"]
        for item in result["features"]
    )

    assert np.isclose(total, 1)


def test_permutation(trained_model):

    model, X, y = trained_model

    result = grouped_permutation_importance(
        model,
        X,
        y,
        {"first": [0], "second": [1, 2]},
    )

    assert len(result["importance"]) == 2


def test_permutation_no_mutation(trained_model):

    model, X, y = trained_model
    original = X.copy()

    grouped_permutation_importance(
        model, X, y, {"group": [0, 1]}
    )

    assert np.array_equal(X, original)


def test_permutation_invalid_group(trained_model):

    model, X, y = trained_model

    with pytest.raises(ValueError):

        grouped_permutation_importance(
            model, X, y, {"invalid": [999]}
        )


def test_calibration(trained_model):

    model, X, y = trained_model

    report = calibration_report(model, X, y)

    assert 0 <= report["expected_calibration_error"] <= 1

    assert sum(
        item["count"]
        for item in report["reliability_curve"]
    ) == len(y)


def test_shap_tree(trained_model):

    pytest.importorskip("shap")

    _, X, y = trained_model

    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42,
    ).fit(X, y)

    result = ShapExplanationEngine(
        max_samples=4
    ).explain(model, X)

    assert result["available"], result.get("reason")
    assert result["samples"] == 4
    assert len(result["local_importance"]) == 4


def test_shap_empty_input(trained_model):

    model, X, _ = trained_model

    with pytest.raises(ValueError):
        ShapExplanationEngine().explain(model, X[:0])

