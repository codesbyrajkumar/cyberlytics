
import polars as pl
import pytest

from cyberlytics.preprocessing.eda import (
    ExploratoryAnalyzer,
)


@pytest.fixture
def analyzer():

    return ExploratoryAnalyzer()


@pytest.fixture
def frame():

    return pl.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [2.0, 4.0, 6.0, 8.0],
        "constant": [1, 1, 1, 1],
        "proto": ["tcp", "tcp", "udp", "udp"],
        "label": [0, 0, 0, 1],
    })


def test_numerical_summary(analyzer, frame):

    result = analyzer.numerical_summary(
        frame,
        ["x"],
    )

    assert result[0]["mean"] == 2.5
    assert result[0]["min"] == 1.0
    assert result[0]["max"] == 4.0


def test_missing_values(analyzer):

    frame = pl.DataFrame({
        "x": [1.0, None, 3.0]
    })

    result = analyzer.numerical_summary(
        frame,
        ["x"],
    )

    assert result[0]["missing"] == 1


def test_categorical_summary(analyzer, frame):

    result = analyzer.categorical_summary(
        frame,
        ["proto"],
    )

    assert result[0]["cardinality"] == 2


def test_class_distribution(analyzer, frame):

    result = analyzer.class_distribution(
        frame,
        "label",
    )

    assert sum(
        row["records"]
        for row in result
    ) == 4


def test_distribution_percentages(analyzer, frame):

    result = analyzer.class_distribution(
        frame,
        "label",
    )

    assert sum(
        row["percentage"]
        for row in result
    ) == pytest.approx(100.0)


def test_imbalance_ratio(analyzer, frame):

    assert analyzer.imbalance_ratio(
        frame,
        "label",
    ) == 3.0


def test_constant_features(analyzer, frame):

    result = analyzer.constant_features(
        frame,
        ["x", "constant"],
    )

    assert result == ["constant"]


def test_correlation_matrix(analyzer, frame):

    result = analyzer.correlation_matrix(
        frame,
        ["x", "y"],
    )

    assert result.loc["x", "y"] == pytest.approx(1.0)


def test_correlated_pairs(analyzer, frame):

    correlation = analyzer.correlation_matrix(
        frame,
        ["x", "y"],
    )

    result = analyzer.highly_correlated_pairs(
        correlation,
        threshold=0.95,
    )

    assert len(result) == 1


def test_invalid_threshold(analyzer, frame):

    correlation = analyzer.correlation_matrix(
        frame,
        ["x", "y"],
    )

    with pytest.raises(ValueError):

        analyzer.highly_correlated_pairs(
            correlation,
            threshold=1.5,
        )


def test_nonfinite_serialization(analyzer):

    assert analyzer.finite_value(
        float("nan")
    ) is None

    assert analyzer.finite_value(
        float("inf")
    ) is None


def test_zero_count(analyzer):

    frame = pl.DataFrame({
        "x": [0.0, 0.0, 1.0]
    })

    result = analyzer.numerical_summary(
        frame,
        ["x"],
    )

    assert result[0]["zero_count"] == 2
