
import secrets

import pytest

from fastapi.testclient import TestClient

from cyberlytics.api.main import create_app
from cyberlytics.security.auth import AuthStore


class SyntheticAnomalyService:

    def predict(self, features):
        return {"predictions": [{"label": 0}]}


class SyntheticResearchService:

    def search(self, query, limit):
        return {"records": ["synthetic result"]}

    def answer(self, question, top_k):
        return {"answer": "Synthetic test answer"}


class SyntheticRiskEngine:

    def assess_vulnerability(self, record, asset_criticality=None):
        return {
            "cve_id": record["cve_id"],
            "risk_score": 60,
            "category": "MEDIUM",
        }


class SyntheticRepository:

    def get(self, cve_id):
        return {"cve_id": cve_id}


class SyntheticCorrelationEngine:

    def correlate(self, events):
        return {"alerts": []}


@pytest.fixture(scope="module")
def backend(tmp_path_factory):

    root = tmp_path_factory.mktemp("advanced_api")

    auth = AuthStore(
        root / "auth.duckdb",
        secrets.token_urlsafe(48),
    )

    password = secrets.token_urlsafe(24)

    auth.create_user("testanalyst", password)

    app = create_app(
        auth,
        root,
        anomaly_service=SyntheticAnomalyService(),
        research_service=SyntheticResearchService(),
        intelligence_repository=SyntheticRepository(),
        risk_engine=SyntheticRiskEngine(),
        correlation_engine=SyntheticCorrelationEngine(),
    )

    with TestClient(app) as client:

        response = client.post(
            "/api/v1/auth/token",
            json={
                "username": "testanalyst",
                "password": password,
            },
        )

        assert response.status_code == 200

        headers = {
            "Authorization":
                "Bearer " + response.json()["access_token"]
        }

        yield client, headers


def test_anomaly(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/anomaly/predict",
        json={"records": [{"duration": 1.0}]},
        headers=headers,
    )

    assert response.status_code == 200


def test_anomaly_requires_named_features(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/anomaly/predict",
        json={"vectors": [[1.0]]},
        headers=headers,
    )

    assert response.status_code == 422


def test_risk(backend):

    client, headers = backend

    response = client.get(
        "/api/v1/vulnerabilities/CVE-2099-99999/risk",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["explanation"]["risk_score"] == 60


def test_semantic_search(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/intelligence/search",
        json={"query": "synthetic"},
        headers=headers,
    )

    assert response.status_code == 200


def test_assistant(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/assistant",
        json={"question": "Synthetic question"},
        headers=headers,
    )

    assert response.status_code == 200


def test_invalid_correlation_input(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/analytics/correlate",
        json={"events": []},
        headers=headers,
    )

    assert response.status_code == 422


def test_assistant_requires_authentication(backend):

    client, _ = backend

    response = client.post(
        "/api/v1/assistant",
        json={"question": "Synthetic question"},
    )

    assert response.status_code == 401

