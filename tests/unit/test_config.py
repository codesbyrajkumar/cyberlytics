
import pytest
from pydantic import ValidationError

from cyberlytics.core.config import (
    ComputeConfig,
    TrainingConfig,
    load_config,
)


def test_load_config():
    settings = load_config()

    assert settings.project.name == "Cyberlytics"
    assert settings.compute.device == "cpu"


def test_invalid_threads():
    with pytest.raises(ValidationError):
        ComputeConfig(threads=0)


def test_invalid_memory():
    with pytest.raises(ValidationError):
        ComputeConfig(max_memory_gb=-1)


def test_invalid_sample_size():
    with pytest.raises(ValidationError):
        TrainingConfig(
            initial_samples=100000,
            max_samples=50000,
        )


def test_invalid_split():
    with pytest.raises(ValidationError):
        TrainingConfig(
            test_size=0.6,
            validation_size=0.5,
        )


def test_missing_config():
    with pytest.raises(FileNotFoundError):
        load_config("missing.yaml")


def test_storage_override(monkeypatch, tmp_path):

    monkeypatch.setenv(
        "CYBERLYTICS_STORAGE_ROOT",
        str(tmp_path),
    )

    settings = load_config()

    assert settings.storage.root == tmp_path
