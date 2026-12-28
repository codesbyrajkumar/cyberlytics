
import numpy as np
import pandas as pd
import polars as pl
import pytest

from cyberlytics.models.anomaly.dataset import (
    AnomalyDatasetBuilder,
)

from cyberlytics.models.anomaly.preprocessor import (
    AnomalyPreprocessor,
)


FEATURES = ["duration", "bytes", "protocol"]


@pytest.fixture
def sample():

    return pl.DataFrame({
        "duration": [1.0, 2.0, 3.0, 4.0],
        "bytes": [100, 200, 300, 400],
        "protocol": ["tcp", "udp", "tcp", "icmp"],
        "label": [0, 0, 1, 1],
    })


@pytest.fixture
def processor():

    return AnomalyPreprocessor(
        ["duration", "bytes"],
        ["protocol"],
    )


def test_normal_training(sample):

    frame = AnomalyDatasetBuilder(
        FEATURES
    ).normal_training(sample)

    assert len(frame) == 2
    assert frame["label"].to_list() == [0, 0]


def test_evaluation_partition(sample):

    frame = AnomalyDatasetBuilder(
        FEATURES
    ).evaluation_partition(sample)

    assert len(frame) == 4


def test_target_leakage():

    with pytest.raises(ValueError):

        AnomalyDatasetBuilder(
            FEATURES + ["label"]
        )


def test_duplicate_features():

    with pytest.raises(ValueError):

        AnomalyDatasetBuilder(
            ["duration", "duration"]
        )


def test_missing_columns(sample):

    with pytest.raises(ValueError):

        AnomalyDatasetBuilder(
            FEATURES
        ).normal_training(
            sample.drop("protocol")
        )


def test_invalid_labels(sample):

    frame = sample.with_columns(
        pl.lit(2).alias("label")
    )

    with pytest.raises(ValueError):

        AnomalyDatasetBuilder(
            FEATURES
        ).normal_training(frame)


def test_no_normal_records(sample):

    frame = sample.filter(
        pl.col("label") == 1
    )

    with pytest.raises(ValueError):

        AnomalyDatasetBuilder(
            FEATURES
        ).normal_training(frame)


def test_single_class_evaluation(sample):

    frame = sample.filter(
        pl.col("label") == 0
    )

    with pytest.raises(ValueError):

        AnomalyDatasetBuilder(
            FEATURES
        ).evaluation_partition(frame)


def test_features_and_target(sample):

    X, y = AnomalyDatasetBuilder(
        FEATURES
    ).features_and_target(sample)

    assert X.shape == (4, 3)
    assert y.dtype == np.int8


def test_dataset_description(sample):

    report = AnomalyDatasetBuilder(
        FEATURES
    ).describe(sample)

    assert report["normal_records"] == 2
    assert report["anomaly_records"] == 2
    assert report["anomaly_ratio"] == 0.5


def test_overlap(sample):

    builder = AnomalyDatasetBuilder(FEATURES)

    assert builder.overlap(
        sample.head(2),
        sample.tail(2),
    ) == 0


def test_overlap_detection(sample):

    builder = AnomalyDatasetBuilder(FEATURES)

    assert builder.overlap(
        sample,
        sample.head(2),
    ) == 2


def test_preprocessor_shape(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    transformed = processor.fit_transform(X)

    assert transformed.shape == (4, 5)


def test_preprocessor_dtype(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    transformed = processor.fit_transform(X)

    assert transformed.dtype == np.float32


def test_unfitted_preprocessor(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    with pytest.raises(RuntimeError):

        processor.transform(X)


def test_unknown_category(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    processor.fit(X)

    changed = X.copy()

    changed["protocol"] = "unknown"

    transformed = processor.transform(changed)

    assert transformed.shape == (4, 5)
    assert np.isfinite(transformed).all()


def test_missing_numerical_value(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    processor.fit(X)

    changed = X.copy()

    changed.loc[0, "duration"] = np.nan

    assert np.isfinite(
        processor.transform(changed)
    ).all()


def test_missing_categorical_value(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    processor.fit(X)

    changed = X.copy()

    changed.loc[0, "protocol"] = None

    assert np.isfinite(
        processor.transform(changed)
    ).all()


def test_feature_names(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    transformed = processor.fit_transform(X)

    assert len(
        processor.feature_names()
    ) == transformed.shape[1]


def test_invalid_input_schema(sample, processor):

    X = sample.select(FEATURES).to_pandas()

    processor.fit(X)

    with pytest.raises(ValueError):

        processor.transform(
            X.drop(columns=["protocol"])
        )
