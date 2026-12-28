
import pytest
from pydantic import ValidationError

from cyberlytics.storage.manager import StorageManager
from cyberlytics.ingestion.schemas import DatasetMetadata
from cyberlytics.ingestion.registry import DatasetRegistry


@pytest.fixture
def dataset():

    return DatasetMetadata(
        dataset_id="test_dataset",
        name="Test Intrusion Dataset",
        version="1.0",
        category="intrusion",
        description="Synthetic metadata for unit testing",
        source_url="https://example.com",
        publisher="Test Publisher",
        task="binary_classification",
        target_columns=["label"],
        tags=["network", "security"],
    )


@pytest.fixture
def registry(tmp_path):

    return DatasetRegistry(
        StorageManager(tmp_path)
    )


def test_register_dataset(registry, dataset):

    registry.register(dataset)

    assert registry.exists(dataset.dataset_id)


def test_retrieve_dataset(registry, dataset):

    registry.register(dataset)

    retrieved = registry.get(dataset.dataset_id)

    assert retrieved == dataset


def test_duplicate_registration(registry, dataset):

    registry.register(dataset)

    with pytest.raises(FileExistsError):
        registry.register(dataset)


def test_overwrite_dataset(registry, dataset):

    registry.register(dataset)

    dataset.version = "2.0"

    registry.register(dataset, overwrite=True)

    assert registry.get(dataset.dataset_id).version == "2.0"


def test_list_datasets(registry, dataset):

    registry.register(dataset)

    assert len(registry.list_datasets()) == 1


def test_category_filter(registry, dataset):

    registry.register(dataset)

    assert len(registry.list_datasets("intrusion")) == 1
    assert len(registry.list_datasets("malware")) == 0


def test_search_dataset(registry, dataset):

    registry.register(dataset)

    assert len(registry.search("network")) == 1
    assert len(registry.search("unknown")) == 0


def test_missing_dataset(registry):

    with pytest.raises(FileNotFoundError):
        registry.get("missing")


def test_invalid_dataset_id(registry):

    with pytest.raises(ValueError):
        registry.get("../outside")


def test_invalid_schema(dataset):

    data = dataset.model_dump()
    data["category"] = "invalid"

    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate(data)


def test_license_default(dataset):

    assert dataset.license_verified is False
    assert dataset.license == "unverified"
