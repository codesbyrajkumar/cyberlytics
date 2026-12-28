
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class DatasetFile(BaseModel):

    filename: str
    format: Literal[
        "csv",
        "parquet",
        "json",
        "zip",
        "tar.gz",
    ]

    split: Literal[
        "train",
        "validation",
        "test",
        "unspecified",
    ] = "unspecified"

    download_url: HttpUrl | None = None
    sha256: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)


class DatasetMetadata(BaseModel):

    dataset_id: str = Field(
        pattern=r"^[a-z0-9_-]+$"
    )

    name: str
    version: str

    category: Literal[
        "intrusion",
        "malware",
        "phishing",
        "anomaly",
        "intelligence",
    ]

    description: str
    source_url: HttpUrl
    publisher: str

    license: str = "unverified"
    license_verified: bool = False

    task: Literal[
        "binary_classification",
        "multiclass_classification",
        "anomaly_detection",
        "intelligence_analysis",
    ]

    target_columns: list[str] = Field(
        default_factory=list
    )

    files: list[DatasetFile] = Field(
        default_factory=list
    )

    tags: list[str] = Field(default_factory=list)

    registered_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
