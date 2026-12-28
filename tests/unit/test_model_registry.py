
import numpy as np
import pytest

from sklearn.dummy import DummyClassifier

from pydantic import ValidationError

from cyberlytics.storage.manager import StorageManager

from cyberlytics.models.intrusion.persistence import (
    ModelStore,
)

from cyberlytics.models.schema import (
    ModelSpecification,
)

from cyberlytics.models.registry import (
    UnifiedModelRegistry,
)


@pytest.fixture
def sample(tmp_path):

    storage = StorageManager(tmp_path)

    X = np.zeros(
        (20, 30),
        dtype=np.float32,
    )

    y = np.array([0, 1] * 10)

    model = DummyClassifier(
        strategy="prior"
    ).fit(X, y)

    artifact = ModelStore(storage).save(
        model,
        "models/sample.joblib",
    )

    specification = ModelSpecification(
        model_id="phishing",
        model_name="dummy",
        dataset_id="synthetic",
        task="binary_classification",
        relative_path=artifact["relative_path"],
        sha256=artifact["sha256"],
        feature_count=30,
        feature_columns=[
            f"feature_{index}"
            for index in range(30)
        ],
        decision_threshold=0.5,
        test_metrics={"accuracy": 0.5},
        test_report="reports/sample.json",
    )

    return storage, specification


def test_register(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    assert len(registry.list_models()) == 1


def test_duplicate_registration(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    with pytest.raises(ValueError):

        registry.register(specification)


def test_overwrite(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    registry.register(
        specification,
        overwrite=True,
    )

    assert len(registry.list_models()) == 1


def test_unknown_model(sample):

    storage, _ = sample

    registry = UnifiedModelRegistry(storage)

    with pytest.raises(KeyError):

        registry.get("unknown")


def test_invalid_cache_capacity(sample):

    storage, _ = sample

    with pytest.raises(ValueError):

        UnifiedModelRegistry(
            storage,
            max_cached_models=0,
        )


def test_checksum_validation(sample):

    storage, specification = sample

    invalid = specification.model_copy(
        update={"sha256": "0" * 64}
    )

    with pytest.raises(ValueError):

        UnifiedModelRegistry(
            storage
        ).register(invalid)


def test_registry_persistence(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    registry.save()

    restored = UnifiedModelRegistry(storage)

    assert restored.restore() == 1

    assert restored.get(
        "phishing"
    ) == specification


def test_lazy_loading(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    assert len(registry.cache) == 0

    model = registry.load("phishing")

    assert hasattr(model, "predict_proba")

    assert len(registry.cache) == 1


def test_cached_model_identity(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    assert registry.load(
        "phishing"
    ) is registry.load("phishing")


def test_unload(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    registry.load("phishing")

    registry.unload("phishing")

    assert len(registry.cache) == 0


def test_clear_cache(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    registry.load("phishing")

    registry.clear_cache()

    assert not registry.cache


def test_verify_all(sample):

    storage, specification = sample

    registry = UnifiedModelRegistry(storage)

    registry.register(specification)

    assert registry.verify_all() == {
        "phishing": True
    }


def test_missing_binary_threshold(sample):

    _, specification = sample

    data = specification.model_dump()

    data["decision_threshold"] = None

    with pytest.raises(ValidationError):

        ModelSpecification.model_validate(data)


def test_feature_count_mismatch(sample):

    _, specification = sample

    data = specification.model_dump()

    data["feature_count"] = 20

    with pytest.raises(ValidationError):

        ModelSpecification.model_validate(data)


def test_invalid_multiclass_threshold(sample):

    _, specification = sample

    data = specification.model_dump()

    data["task"] = "multiclass_classification"

    with pytest.raises(ValidationError):

        ModelSpecification.model_validate(data)
