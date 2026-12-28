
import numpy as np
import pandas as pd
import pytest

from cyberlytics.ingestion.unsw_nb15 import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)

from cyberlytics.models.intrusion.trainer import (
    ModelTrainer,
)

from cyberlytics.models.intrusion.benchmark import (
    InferenceBenchmark,
)

from cyberlytics.models.intrusion.experiment import (
    ExperimentTracker,
)

from cyberlytics.models.intrusion.persistence import (
    ModelStore,
)

from cyberlytics.storage.manager import StorageManager


@pytest.fixture
def data():

    rng = np.random.default_rng(42)

    features = pd.DataFrame({
        column: rng.normal(size=200)
        for column in NUMERICAL_FEATURES
    })

    for column in CATEGORICAL_FEATURES:

        features[column] = rng.choice(
            ["a", "b"],
            size=200,
        )

    labels = (
        features["dur"] > 0
    ).astype(int).to_numpy()

    return (
        features.iloc[:150],
        labels[:150],
        features.iloc[150:],
        labels[150:],
    )


@pytest.fixture
def trained(data):

    return ModelTrainer().train(
        "logistic_regression",
        *data,
    )


def test_training(trained):

    pipeline, report = trained

    assert report["training_records"] == 150
    assert report["validation_records"] == 50
    assert hasattr(pipeline, "classes_")


def test_training_time(trained):

    _, report = trained

    assert report["training_seconds"] > 0


def test_training_metrics(trained):

    _, report = trained

    assert 0 <= report["metrics"]["f1_macro"] <= 1


def test_binary_auc(trained):

    _, report = trained

    assert "roc_auc" in report["metrics"]


def test_configuration_parameters(data):

    pipeline, _ = ModelTrainer().train(
        "decision_tree",
        *data,
        parameters={"max_depth": 3},
    )

    assert (
        pipeline.named_steps["classifier"].max_depth
        == 3
    )


def test_benchmark(trained, data):

    pipeline, _ = trained

    result = InferenceBenchmark(
        repetitions=3
    ).measure(
        pipeline,
        data[2],
    )

    assert result["records_per_second"] > 0
    assert len(result["measurements_ms"]) == 3


def test_benchmark_batch_size(trained, data):

    pipeline, _ = trained

    result = InferenceBenchmark().measure(
        pipeline,
        data[2],
        batch_size=10,
    )

    assert result["batch_size"] == 10


def test_invalid_repetitions():

    with pytest.raises(ValueError):

        InferenceBenchmark(repetitions=0)


def test_invalid_batch(trained, data):

    pipeline, _ = trained

    with pytest.raises(ValueError):

        InferenceBenchmark().measure(
            pipeline,
            data[2],
            batch_size=0,
        )


def test_experiment_save(tmp_path, trained):

    _, report = trained

    storage = StorageManager(tmp_path)

    tracker = ExperimentTracker(storage)

    record = tracker.save(
        report,
        task="binary",
        dataset_id="synthetic",
    )

    assert record["experiment_id"]
    assert record["dataset_id"] == "synthetic"


def test_invalid_experiment_task(tmp_path):

    tracker = ExperimentTracker(
        StorageManager(tmp_path)
    )

    with pytest.raises(ValueError):

        tracker.save(
            {},
            task="../invalid",
            dataset_id="synthetic",
        )


def test_leaderboard(tmp_path, trained):

    _, report = trained

    tracker = ExperimentTracker(
        StorageManager(tmp_path)
    )

    record = tracker.save(
        report,
        task="binary",
        dataset_id="synthetic",
    )

    result = tracker.leaderboard([record])

    assert len(result) == 1
    assert result[0]["model"] == "logistic_regression"


def test_model_persistence(
    tmp_path,
    trained,
    data,
):

    pipeline, _ = trained

    store = ModelStore(
        StorageManager(tmp_path)
    )

    info = store.save(
        pipeline,
        "model.joblib",
    )

    restored = store.load(
        info["relative_path"],
        info["sha256"],
    )

    assert np.array_equal(
        pipeline.predict(data[2]),
        restored.predict(data[2]),
    )


def test_model_checksum_failure(
    tmp_path,
    trained,
):

    pipeline, _ = trained

    store = ModelStore(
        StorageManager(tmp_path)
    )

    info = store.save(
        pipeline,
        "model.joblib",
    )

    with pytest.raises(ValueError):

        store.load(
            info["relative_path"],
            "0" * 64,
        )
