
import threading

import numpy as np
import pandas as pd

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.encoders import jsonable_encoder

from pydantic import BaseModel, Field, FiniteFloat, model_validator


MODEL_IDS = (
    "intrusion_binary",
    "intrusion_multiclass",
    "malware",
    "phishing",
)

Vector = Annotated[
    list[FiniteFloat],
    Field(min_length=1, max_length=4096),
]

Record = Annotated[
    dict[str, int | FiniteFloat | str | None],
    Field(min_length=1, max_length=128),
]


class PredictionRequest(BaseModel):

    vectors: list[Vector] | None = Field(
        default=None,
        min_length=1,
        max_length=16,
    )

    records: list[Record] | None = Field(
        default=None,
        min_length=1,
        max_length=16,
    )

    @model_validator(mode="after")
    def validate_input(self):

        if (self.vectors is None) == (self.records is None):

            raise ValueError(
                "Supply exactly one of vectors or records"
            )

        if self.records is not None:

            columns = set(self.records[0])

            for record in self.records:

                if set(record) != columns:
                    raise ValueError("Inconsistent record columns")

                for key, value in record.items():

                    if len(key) > 128:
                        raise ValueError("Feature name too long")

                    if isinstance(value, str) and len(value) > 256:
                        raise ValueError("Feature value too long")

        return self

    def to_features(self):

        if self.records is not None:
            return pd.DataFrame(self.records)

        array = np.asarray(self.vectors, dtype=float)

        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError("Invalid feature matrix")

        return array


def encode_result(result):

    return jsonable_encoder(
        result,
        custom_encoder={
            np.ndarray: lambda value: value.tolist(),
            np.integer: int,
            np.floating: float,
            np.bool_: bool,
        },
    )


def build_data_router(
    current_user,
    prediction_service=None,
    intelligence_repository=None,
):

    router = APIRouter(
        prefix="/api/v1",
        dependencies=[Depends(current_user)],
    )

    inference_lock = threading.Lock()

    if prediction_service is not None:

        @router.post("/predict/{model_id}")
        def predict(model_id: str, request: PredictionRequest):

            if model_id not in MODEL_IDS:

                raise HTTPException(
                    status_code=404,
                    detail="Unknown model",
                )

            try:

                features = request.to_features()

                with inference_lock:

                    result = prediction_service.predict(
                        model_id,
                        features,
                    )

                return encode_result(result)

            except (ValueError, TypeError, KeyError):

                raise HTTPException(
                    status_code=422,
                    detail="Invalid model features",
                )

    if intelligence_repository is not None:

        @router.get("/intelligence/statistics")
        def statistics():

            return intelligence_repository.statistics()

        @router.get("/vulnerabilities")
        def vulnerabilities(
            query: str = Query(default="", max_length=160),
            limit: int = Query(default=20, ge=1, le=100),
            offset: int = Query(default=0, ge=0, le=100000),
        ):

            return encode_result(
                intelligence_repository.search(
                    query,
                    limit,
                    offset,
                )
            )

        @router.get("/vulnerabilities/{cve_id}")
        def vulnerability(cve_id: str):

            record = intelligence_repository.get(cve_id)

            if record is None:

                raise HTTPException(
                    status_code=404,
                    detail="Vulnerability not found",
                )

            return encode_result(record)

    return router
