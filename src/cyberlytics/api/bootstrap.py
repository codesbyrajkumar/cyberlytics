from cyberlytics.storage.manager import StorageManager
from cyberlytics.models.registry import UnifiedModelRegistry

import os

from pathlib import Path

from cyberlytics.api.main import create_app
from cyberlytics.security.auth import AuthStore
from cyberlytics.models.prediction import PredictionService
from cyberlytics.database.intelligence import IntelligenceRepository

from cyberlytics.api.research_services import (
    AnomalyService,
    ResearchService,
)

from cyberlytics.risk.engine import VulnerabilityRiskEngine
from cyberlytics.correlation.engine import ThreatCorrelationEngine


def create_local_app():

    root = Path(os.environ["CYBERLYTICS_STORAGE_ROOT"])

    runtime = Path(
        os.environ.get(
            "CYBERLYTICS_RUNTIME_ROOT",
            str(Path.home() / ".cyberlytics"),
        )
    )

    auth = AuthStore(
        runtime / "auth.duckdb",
        os.environ["CYBERLYTICS_JWT_SECRET"],
    )

    storage = StorageManager(root)

    registry = UnifiedModelRegistry(
        storage,
        max_cached_models=2,
    )

    registry.restore()

    return create_app(
        auth,
        root,
        prediction_service=PredictionService(registry, threads=2),
        intelligence_repository=IntelligenceRepository(
            root / "data/processed/intelligence/intelligence.duckdb"
        ),
        anomaly_service=AnomalyService(root),
        research_service=ResearchService(root),
        risk_engine=VulnerabilityRiskEngine(),
        correlation_engine=ThreatCorrelationEngine(),
        audit_path=runtime / "audit.jsonl",
    )
