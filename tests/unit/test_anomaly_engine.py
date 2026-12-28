
import numpy as np
import pytest

from cyberlytics.models.anomaly.engine import (
    validate_matrix,
    IsolationForestDetector,
    NeuralAutoencoder,
    ScoreNormalizer,
    AnomalyThresholdOptimizer,
    HybridAnomalyDetector,
)


@pytest.fixture(scope="module")
def data():

    rng = np.random.default_rng(42)

    normal = rng.normal(
        0, 1, (256, 8)
    ).astype(np.float32)

    anomalies = rng.normal(
        8, 1, (64, 8)
    ).astype(np.float32)

    X = np.concatenate([normal, anomalies])

    y = np.array([0] * 256 + [1] * 64)

    return normal, anomalies, X, y


@pytest.fixture(scope="module")
def detectors(data):

    normal, _, _, _ = data

    isolation = IsolationForestDetector(
        n_estimators=10,
        max_samples=64,
    ).fit(normal)

    autoencoder = NeuralAutoencoder(
        max_epochs=3,
        patience=2,
        batch_size=32,
    ).fit(normal)

    return isolation, autoencoder


@pytest.fixture(scope="module")
def hybrid(data, detectors):

    normal, _, _, _ = data

    isolation, autoencoder = detectors

    return HybridAnomalyDetector(
        isolation,
        autoencoder,
        ScoreNormalizer().fit(isolation.score(normal)),
        ScoreNormalizer().fit(autoencoder.score(normal)),
    )


def test_matrix_shape(data):

    assert validate_matrix(data[0]).shape == (256, 8)


def test_invalid_dimensions():

    with pytest.raises(ValueError):
        validate_matrix(np.zeros(8))


def test_empty_matrix():

    with pytest.raises(ValueError):
        validate_matrix(np.zeros((0, 8)))


def test_nonfinite_matrix():

    with pytest.raises(ValueError):
        validate_matrix([[np.inf]])


def test_dimension_mismatch(data):

    with pytest.raises(ValueError):
        validate_matrix(data[0], dimension=10)


def test_isolation_score_shape(data, detectors):

    assert detectors[0].score(data[0]).shape == (256,)


def test_isolation_anomaly_separation(data, detectors):

    normal, anomalies, _, _ = data

    assert (
        detectors[0].score(anomalies).mean()
        > detectors[0].score(normal).mean()
    )


def test_unfitted_isolation(data):

    with pytest.raises(RuntimeError):
        IsolationForestDetector().score(data[0])


def test_autoencoder_reconstruction(data, detectors):

    assert detectors[1].reconstruct(
        data[0]
    ).shape == (256, 8)


def test_autoencoder_score_shape(data, detectors):

    assert detectors[1].score(data[0]).shape == (256,)


def test_autoencoder_nonnegative_error(data, detectors):

    assert np.all(detectors[1].score(data[0]) >= 0)


def test_autoencoder_anomaly_separation(data, detectors):

    normal, anomalies, _, _ = data

    assert (
        detectors[1].score(anomalies).mean()
        > detectors[1].score(normal).mean()
    )


def test_autoencoder_history(detectors):

    assert len(detectors[1].history) <= 3


def test_invalid_epochs():

    with pytest.raises(ValueError):
        NeuralAutoencoder(max_epochs=0)


def test_normalizer_range():

    normalizer = ScoreNormalizer().fit([1, 2, 3])

    scores = normalizer.transform([0, 2, 4])

    assert np.all(scores >= 0)
    assert np.all(scores <= 1)


def test_normalizer_monotonicity():

    normalizer = ScoreNormalizer().fit([1, 2, 3])

    assert np.all(
        np.diff(normalizer.transform([0, 1, 2, 3, 4])) >= 0
    )


def test_unfitted_normalizer():

    with pytest.raises(RuntimeError):
        ScoreNormalizer().transform([1, 2])


def test_threshold_optimizer():

    best, results = AnomalyThresholdOptimizer().optimize(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert best["f1_macro"] == 1
    assert len(results) > 0


def test_invalid_threshold_labels():

    with pytest.raises(ValueError):

        AnomalyThresholdOptimizer().optimize(
            [0, 0],
            [0.1, 0.2],
        )


def test_threshold_length_mismatch():

    with pytest.raises(ValueError):

        AnomalyThresholdOptimizer().optimize(
            [0, 1],
            [0.1],
        )


def test_hybrid_prediction(data, hybrid):

    predictions, scores = hybrid.predict(data[2])

    assert predictions.shape == (320,)
    assert scores.shape == (320,)

    assert set(predictions).issubset({0, 1})


def test_hybrid_score_range(data, hybrid):

    scores = hybrid.score(data[2])

    assert np.all(scores >= 0)
    assert np.all(scores <= 1)


def test_hybrid_components(data, hybrid):

    first, second = hybrid.score_components(data[2])

    assert np.allclose(
        hybrid.score(data[2]),
        0.5 * first + 0.5 * second,
    )


def test_hybrid_benchmark(data, hybrid):

    report = hybrid.benchmark(
        data[2],
        batch_size=32,
        repetitions=2,
    )

    assert report["batch_size"] == 32
    assert report["median_ms"] > 0
    assert report["records_per_second"] > 0


def test_invalid_benchmark(data, hybrid):

    with pytest.raises(ValueError):
        hybrid.benchmark(data[2], batch_size=0)
