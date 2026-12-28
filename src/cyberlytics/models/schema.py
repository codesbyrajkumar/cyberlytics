
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator,
)


class ModelSpecification(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    model_id: Literal[
        "intrusion_binary",
        "intrusion_multiclass",
        "malware",
        "phishing",
    ]

    model_name: str

    dataset_id: str

    task: Literal[
        "binary_classification",
        "multiclass_classification",
    ]

    version: str = "1.0.0"

    relative_path: str

    sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    feature_count: int = Field(gt=0)

    feature_columns: list[str] | None = None

    decision_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    test_metrics: dict

    test_report: str

    license_verified: bool = False

    commercial_use: bool = False

    @model_validator(mode="after")
    def validate_specification(self):

        if self.task == "binary_classification":

            if self.decision_threshold is None:

                raise ValueError(
                    "Binary threshold required"
                )

        if self.task == "multiclass_classification":

            if self.decision_threshold is not None:

                raise ValueError(
                    "Multiclass threshold unsupported"
                )

        if self.feature_columns is not None:

            if len(self.feature_columns) != self.feature_count:

                raise ValueError(
                    "Feature count mismatch"
                )

            if len(set(self.feature_columns)) != self.feature_count:

                raise ValueError(
                    "Duplicate feature names"
                )

        return self
