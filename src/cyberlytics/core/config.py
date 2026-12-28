
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    name: str = "Cyberlytics"
    version: str = "0.1.0"
    environment: str = "development"
    random_seed: int = 42


class ComputeConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cpu"
    threads: int = Field(default=2, ge=1)
    max_memory_gb: float = Field(default=6, gt=0)
    batch_size: int = Field(default=10000, ge=1)


class StorageConfig(BaseModel):
    provider: str = "google_drive"
    root: Path
    local_root: Path


class TrainingConfig(BaseModel):
    initial_samples: int = Field(default=50000, ge=1)
    max_samples: int = Field(default=100000, ge=1)
    test_size: float = Field(default=0.2, gt=0, lt=1)
    validation_size: float = Field(default=0.2, gt=0, lt=1)
    neural_batch_size: int = Field(default=128, ge=1)
    max_epochs: int = Field(default=20, ge=1)
    early_stopping_patience: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def validate_training(self):
        if self.initial_samples > self.max_samples:
            raise ValueError("Initial samples exceed maximum samples")

        if self.test_size + self.validation_size >= 1:
            raise ValueError("Invalid dataset split")

        return self


class LoggingConfig(BaseModel):
    level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"
    persist: bool = True


class Settings(BaseModel):
    project: ProjectConfig
    compute: ComputeConfig
    storage: StorageConfig
    training: TrainingConfig
    logging: LoggingConfig


def load_config(
    config_path: str | Path = "configs/default.yaml",
) -> Settings:

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid configuration document")

    overrides = {
        "CYBERLYTICS_STORAGE_ROOT": ("storage", "root"),
        "CYBERLYTICS_PROJECT_ROOT": ("storage", "local_root"),
        "CYBERLYTICS_DEVICE": ("compute", "device"),
    }

    for variable, (section, key) in overrides.items():
        value = os.getenv(variable)

        if value:
            data.setdefault(section, {})[key] = value

    return Settings.model_validate(data)
