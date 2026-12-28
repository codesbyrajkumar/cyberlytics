
import numpy as np
import pandas as pd
import pytest

from cyberlytics.models.phishing.preprocessing import (
    PhishingPreprocessor,
)

from cyberlytics.models.phishing.dataset import (
    PhishingDataset,
)

from cyberlytics.models.phishing.factory import (
    PHISHING_MODEL_NAMES,
    build_phishing_pipeline,
)

from cyberlytics.models.phishing.trainer import (
    PhishingTrainer,
)


FEATURES = [
    f"feature_{index}"
    for index in range(30)
]


@pytest.fixture
def sample():

    rng = np.random.default_rng(42)

    frame = pd.DataFrame(
        rng.integers(-1, 2, size=(200, 30)),
        columns=FEATURES,
    )

    frame["label"] = [0, 1] * 100

    return frame


def test_clean_dataset(sample):

    clean, report = PhishingPreprocessor(
        FEATURES
    ).clean(sample)

    assert len(clean) == 200
    assert report["clean_records"] == 200


def test_duplicate_removal(sample):

    frame = pd.concat(
        [sample, sample.iloc[:10]],
        ignore_index=True,
    )

    clean, report = PhishingPreprocessor(
        FEATURES
    ).clean(frame)

    assert len(clean) == 200
    assert report["duplicate_rows_removed"] == 10


def test_conflicting_labels(sample):

    duplicate = sample.iloc[:1].copy()

    duplicate["label"] = 1

    frame = pd.concat(
        [sample, duplicate],
        ignore_index=True,
    )

    clean, report = PhishingPreprocessor(
        FEATURES
    ).clean(frame)

    assert len(clean) == 199
    assert report["conflicting_rows_removed"] == 2


def test_missing_columns(sample):

    with pytest.raises(ValueError):

        PhishingPreprocessor(FEATURES).clean(
            sample.drop(columns=[FEATURES[0]])
        )


def test_invalid_feature_count():

    with pytest.raises(ValueError):

        PhishingPreprocessor(FEATURES[:10])


def test_target_leakage():

    with pytest.raises(ValueError):

        PhishingPreprocessor(
            FEATURES[:29] + ["label"]
        )


def test_nonfinite_features(sample):

    sample.loc[0, FEATURES[0]] = np.nan

    with pytest.raises(ValueError):

        PhishingPreprocessor(FEATURES).clean(sample)


def test_invalid_labels(sample):

    sample.loc[0, "label"] = 2

    with pytest.raises(ValueError):

        PhishingPreprocessor(FEATURES).clean(sample)


def test_partition_sizes(sample):

    partitions = PhishingPreprocessor(
        FEATURES
    ).split(sample)

    assert len(partitions["train"]) == 128
    assert len(partitions["validation"]) == 32
    assert len(partitions["test"]) == 40


def test_partition_overlap(sample):

    processor = PhishingPreprocessor(FEATURES)

    partitions = processor.split(sample)

    assert processor.overlap(
        partitions["train"],
        partitions["test"],
    ) == 0

    assert processor.overlap(
        partitions["train"],
        partitions["validation"],
    ) == 0

    assert processor.overlap(
        partitions["validation"],
        partitions["test"],
    ) == 0


def test_overlap_detection(sample):

    processor = PhishingPreprocessor(FEATURES)

    assert processor.overlap(
        sample.iloc[:10],
        sample.iloc[:5],
    ) == 5


def test_reproducible_split(sample):

    processor = PhishingPreprocessor(FEATURES)

    first = processor.split(sample)
    second = processor.split(sample)

    assert first["train"].equals(second["train"])


def test_invalid_test_size(sample):

    with pytest.raises(ValueError):

        PhishingPreprocessor(FEATURES).split(
            sample,
            test_size=1,
        )


def test_dataset_conversion(sample):

    features, labels = PhishingDataset(
        None,
        FEATURES,
    ).features_and_target(sample)

    assert features.shape == (200, 30)
    assert features.dtype == np.float32
    assert labels.dtype == np.int8


def test_invalid_dataset_partition():

    with pytest.raises(ValueError):

        PhishingDataset(
            None,
            FEATURES,
        ).load("unknown")


@pytest.mark.parametrize(
    "name",
    PHISHING_MODEL_NAMES,
)
def test_model_factory(name):

    model = build_phishing_pipeline(name)

    assert hasattr(model, "fit")
    assert hasattr(model, "predict_proba")


def test_unknown_model():

    with pytest.raises(ValueError):

        build_phishing_pipeline("unknown")


def test_dummy_training(sample):

    X, y = PhishingDataset(
        None,
        FEATURES,
    ).features_and_target(sample)

    model, report = PhishingTrainer().train(
        "dummy",
        X[:160],
        y[:160],
        X[160:],
        y[160:],
    )

    assert report["metrics"]["accuracy"] == 0.5
    assert report["training_records"] == 160


def test_logistic_training(sample):

    X, y = PhishingDataset(
        None,
        FEATURES,
    ).features_and_target(sample)

    model, report = PhishingTrainer().train(
        "logistic_regression",
        X[:160],
        y[:160],
        X[160:],
        y[160:],
    )

    assert 0 <= report["metrics"]["f1_macro"] <= 1

    assert model.predict(
        X[160:]
    ).shape == (40,)


def test_random_forest_training(sample):

    X, y = PhishingDataset(
        None,
        FEATURES,
    ).features_and_target(sample)

    model, report = PhishingTrainer().train(
        "random_forest",
        X[:160],
        y[:160],
        X[160:],
        y[160:],
        parameters={
            "n_estimators": 5,
            "max_depth": 3,
        },
    )

    assert model.predict_proba(
        X[160:]
    ).shape == (40, 2)
