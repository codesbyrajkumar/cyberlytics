
import secrets

import duckdb
import pytest

from fastapi.testclient import TestClient

from cyberlytics.api.main import create_app
from cyberlytics.security.auth import AuthStore
from cyberlytics.database.intelligence import (
    IntelligenceRepository,
)


class SyntheticPredictionService:

    def predict(self, model_id, features):

        return {
            "model_id": model_id,
            "records": len(features),
        }


@pytest.fixture(scope="module")
def backend(tmp_path_factory):

    root = tmp_path_factory.mktemp("data_api")

    database_path = root / "intelligence.duckdb"

    with duckdb.connect(str(database_path)) as connection:

        connection.execute("""
            CREATE TABLE vulnerabilities (
                cve_id VARCHAR PRIMARY KEY,
                description VARCHAR
            )
        """)

        connection.execute(
            "INSERT INTO vulnerabilities VALUES (?, ?)",
            ["CVE-2099-99999", "Synthetic test record"],
        )

    repository = IntelligenceRepository(database_path)

    auth = AuthStore(
        root / "auth.duckdb",
        secrets.token_urlsafe(48),
    )

    password = secrets.token_urlsafe(24)

    auth.create_user("testanalyst", password)

    app = create_app(
        auth,
        root,
        prediction_service=SyntheticPredictionService(),
        intelligence_repository=repository,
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


def test_numeric_prediction(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/predict/malware",
        json={"vectors": [[1.0, 2.0]]},
        headers=headers,
    )

    assert response.status_code == 200


def test_named_prediction(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/predict/intrusion_binary",
        json={"records": [{"duration": 1.2}]},
        headers=headers,
    )

    assert response.status_code == 200


def test_missing_features(backend):

    client, headers = backend

    response = client.post(
        "/api/v1/predict/malware",
        json={},
        headers=headers,
    )

    assert response.status_code == 422


def test_prediction_requires_auth(backend):

    client, _ = backend

    response = client.post(
        "/api/v1/predict/malware",
        json={"vectors": [[1, 2]]},
    )

    assert response.status_code == 401


def test_vulnerability_search(backend):

    client, headers = backend

    result = client.get(
        "/api/v1/vulnerabilities",
        params={"query": "Synthetic"},
        headers=headers,
    )

    assert result.status_code == 200
    assert result.json()["count"] == 1


def test_vulnerability_not_found(backend):

    client, headers = backend

    response = client.get(
        "/api/v1/vulnerabilities/CVE-2099-00001",
        headers=headers,
    )

    assert response.status_code == 404


def test_statistics(backend):

    client, headers = backend

    response = client.get(
        "/api/v1/intelligence/statistics",
        headers=headers,
    )

    assert response.json()["vulnerabilities"] == 1


def test_search_parameterization(backend):

    client, headers = backend

    response = client.get(
        "/api/v1/vulnerabilities",
        params={"query": "' OR 1=1 --"},
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["count"] == 0

