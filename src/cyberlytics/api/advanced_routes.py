
import json

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, AwareDatetime, Field, FiniteFloat

from .data_routes import PredictionRequest, encode_result

from cyberlytics.explainability.service import (
    explain_risk_assessment,
)


class SearchRequest(BaseModel):

    query: str = Field(min_length=1, max_length=512)
    top_k: int = Field(default=5, ge=1, le=10)


class AssistantRequest(BaseModel):

    question: str = Field(min_length=1, max_length=512)
    top_k: int = Field(default=5, ge=1, le=10)


class CorrelationEvent(BaseModel):

    event_id: str = Field(min_length=1, max_length=96)
    asset_id: str = Field(min_length=1, max_length=96)
    source: str = Field(min_length=1, max_length=64)
    timestamp: AwareDatetime
    score: FiniteFloat = Field(ge=0, le=1)


class CorrelationRequest(BaseModel):

    events: list[CorrelationEvent] = Field(
        min_length=1,
        max_length=100,
    )


def build_advanced_router(
    current_user,
    storage_root,
    anomaly_service=None,
    research_service=None,
    risk_engine=None,
    correlation_engine=None,
    intelligence_repository=None,
):

    router = APIRouter(
        prefix="/api/v1",
        dependencies=[Depends(current_user)],
    )

    root = Path(storage_root)

    if anomaly_service is not None:

        @router.post("/anomaly/predict")
        def anomaly(request: PredictionRequest):

            if request.records is None:

                raise HTTPException(
                    status_code=422,
                    detail="Named network records required",
                )

            try:

                return encode_result(
                    anomaly_service.predict(
                        request.to_features()
                    )
                )

            except (ValueError, TypeError, KeyError):

                raise HTTPException(
                    status_code=422,
                    detail="Invalid network features",
                )

    if risk_engine is not None and intelligence_repository is not None:

        @router.get("/vulnerabilities/{cve_id}/risk")
        def risk(
            cve_id: str,
            asset_criticality: float | None = Query(default=None),
        ):

            record = intelligence_repository.get(cve_id)

            if record is None:

                raise HTTPException(
                    status_code=404,
                    detail="Vulnerability not found",
                )

            try:

                assessment = risk_engine.assess_vulnerability(
                    record,
                    asset_criticality=asset_criticality,
                )

                return encode_result({
                    "assessment": assessment,
                    "explanation": explain_risk_assessment(
                        assessment
                    ),
                })

            except (ValueError, TypeError):

                raise HTTPException(
                    status_code=422,
                    detail="Invalid risk inputs",
                )

    if correlation_engine is not None:

        @router.post("/analytics/correlate")
        def correlate(request: CorrelationRequest):

            events = [
                event.model_dump(mode="json")
                for event in request.events
            ]

            try:

                return encode_result(
                    correlation_engine.correlate(events)
                )

            except (ValueError, TypeError, KeyError):

                raise HTTPException(
                    status_code=422,
                    detail="Invalid defensive event records",
                )

    if research_service is not None:

        @router.post("/intelligence/search")
        def semantic_search(request: SearchRequest):

            try:

                return encode_result(
                    research_service.search(
                        request.query,
                        limit=request.top_k,
                    )
                )

            except ValueError:

                raise HTTPException(
                    status_code=422,
                    detail="Invalid search query",
                )

        @router.post("/assistant")
        def assistant(request: AssistantRequest):

            try:

                return encode_result(
                    research_service.answer(
                        request.question,
                        top_k=request.top_k,
                    )
                )

            except ValueError:

                raise HTTPException(
                    status_code=422,
                    detail="Invalid question",
                )

    @router.get("/intelligence/feeds")
    def feed_status():

        records = []

        for source in ("cisa", "epss", "mitre", "nvd"):

            path = root / "feeds/metadata" / f"{source}_latest.json"

            item = {
                "source": source,
                "snapshot_available": path.exists(),
            }

            if path.exists():

                metadata = json.loads(path.read_text())

                for key in (
                    "sha256",
                    "size_bytes",
                    "retrieved_at",
                    "created_at",
                    "record_count",
                ):

                    if key in metadata:
                        item[key] = metadata[key]

            records.append(item)

        return {"feeds": records}

    @router.get("/reports")
    def reports():

        manifest_path = (
            root / "reports/explainability/manifest.json"
        )

        if not manifest_path.exists():
            return {"reports": []}

        manifest = json.loads(manifest_path.read_text())

        return {
            "reports": [
                {
                    "name": Path(item["relative_path"]).name,
                    "size_bytes": item["size_bytes"],
                }
                for item in manifest["artifacts"]
            ]
        }

    return router
