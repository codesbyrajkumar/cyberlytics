
import polars as pl
import pytest

from cyberlytics.ingestion.quality import (
    DataQualityAnalyzer,
)

from cyberlytics.ingestion.leakage import (
    LeakageDetector,
)


@pytest.fixture
def analyzer():
    return DataQualityAnalyzer()


@pytest.fixture
def detector():
    return LeakageDetector()


def test_missing_values(analyzer):

    frame = pl.DataFrame({
        "x": [1, None, 3],
        "y": [None, 2, 3],
    })

    result = analyzer.missing_values(frame)

    assert result["total_missing"] == 2


def test_no_missing_values(analyzer):

    frame = pl.DataFrame({
        "x": [1, 2, 3],
    })

    assert analyzer.missing_values(
        frame
    )["total_missing"] == 0


def test_numerical_integrity(analyzer):

    frame = pl.DataFrame({
        "x": [
            1.0,
            float("nan"),
            float("inf"),
            -1.0,
        ],
    })

    result = analyzer.numerical_integrity(
        frame,
        ["x"],
    )

    assert result["x"]["nan"] == 1
    assert result["x"]["infinite"] == 1
    assert result["x"]["negative"] == 1


def test_valid_numerical_values(analyzer):

    frame = pl.DataFrame({
        "x": [1.0, 2.0, 3.0],
    })

    assert analyzer.numerical_integrity(
        frame,
        ["x"],
    ) == {}


def test_categorical_integrity(analyzer):

    frame = pl.DataFrame({
        "proto": ["tcp", "udp", "", None],
    })

    result = analyzer.categorical_integrity(
        frame,
        ["proto"],
    )

    assert result["proto"]["empty_count"] == 1
    assert result["proto"]["null_count"] == 1


def test_duplicate_features(analyzer):

    frame = pl.DataFrame({
        "x": [1, 1, 2],
        "label": [0, 0, 1],
    })

    result = analyzer.duplicate_analysis(
        frame,
        ["x"],
        ["label"],
    )

    assert result["duplicate_feature_rows"] == 1
    assert result["duplicate_feature_target_rows"] == 1


def test_conflicting_targets(analyzer):

    frame = pl.DataFrame({
        "x": [1, 1, 2],
        "label": [0, 1, 1],
    })

    result = analyzer.duplicate_analysis(
        frame,
        ["x"],
        ["label"],
    )

    assert result["conflicting_feature_groups"] == 1
    assert result["conflicting_target_rows"] == 2


def test_no_leakage(detector):

    train = pl.DataFrame({
        "x": [1, 2],
    })

    test = pl.DataFrame({
        "x": [3, 4],
    })

    result = detector.analyze(
        train,
        test,
        ["x"],
    )

    assert not result["leakage_detected"]


def test_leakage_detected(detector):

    train = pl.DataFrame({
        "x": [1, 2, 3],
    })

    test = pl.DataFrame({
        "x": [3, 4],
    })

    result = detector.analyze(
        train,
        test,
        ["x"],
    )

    assert result["leakage_detected"]
    assert result["overlapping_unique_vectors"] == 1


def test_duplicate_overlap_counts(detector):

    train = pl.DataFrame({
        "x": [1, 2, 2],
    })

    test = pl.DataFrame({
        "x": [2, 2, 3],
    })

    result = detector.analyze(
        train,
        test,
        ["x"],
    )

    assert result["overlapping_unique_vectors"] == 1
    assert result["overlapping_training_rows"] == 2
    assert result["overlapping_testing_rows"] == 2


def test_remove_training_overlap(detector):

    train = pl.DataFrame({
        "x": [1, 2, 3],
        "label": [0, 1, 1],
    })

    test = pl.DataFrame({
        "x": [3, 4],
        "label": [0, 1],
    })

    clean = detector.remove_training_overlap(
        train,
        test,
        ["x"],
    )

    assert clean.height == 2
    assert test.height == 2

    assert not detector.analyze(
        clean,
        test,
        ["x"],
    )["leakage_detected"]


def test_null_overlap(detector):

    train = pl.DataFrame({
        "x": [1, None],
    })

    test = pl.DataFrame({
        "x": [2, None],
    })

    result = detector.analyze(
        train,
        test,
        ["x"],
    )

    assert result["overlapping_unique_vectors"] == 1


def test_empty_features(detector):

    frame = pl.DataFrame({
        "x": [1, 2],
    })

    with pytest.raises(ValueError):

        detector.analyze(
            frame,
            frame,
            [],
        )


def test_complete_quality_report(analyzer):

    frame = pl.DataFrame({
        "x": [1.0, 2.0],
        "proto": ["tcp", "udp"],
        "label": [0, 1],
    })

    result = analyzer.analyze(
        frame,
        ["x", "proto"],
        ["x"],
        ["proto"],
        ["label"],
    )

    assert result["rows"] == 2
    assert result["columns"] == 3
    assert result["missing_values"]["total_missing"] == 0
