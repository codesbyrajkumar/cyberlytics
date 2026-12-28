
import hashlib
import json
import secrets

import pytest

from fastapi.testclient import TestClient

from cyberlytics.security.auth import (
    AuthStore,
    AuthenticationError,
)

from cyberlytics.api.main import create_app


PASSWORD = "Synthetic-Test-Password-123"


@pytest.fixture(scope="module")
def backend(tmp_path_factory):

    root = tmp_path_factory.mktemp("backend")

    auth = AuthStore(
        root / "auth.duckdb",
        secrets.token_urlsafe(48),
    )

    auth.create_user("admin", PASSWORD, "admin")
    auth.create_user("analyst", PASSWORD, "analyst")

    reports = root / "reports/explainability"
    reports.mkdir(parents=True)

    payload = json.dumps({
        "model_id": "malware",
        "calibration": {},
        "permutation": {},
        "shap": {},
    }).encode()

    report = reports / "malware.json"
    report.write_bytes(payload)

    (reports / "manifest.json").write_text(
        json.dumps({
            "artifacts": [{
                "relative_path": "reports/explainability/malware.json",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }]
        })
    )

    app = create_app(auth, root)

    with TestClient(app) as client:
        yield client, auth


def login(client, username):

    response = client.post(
        "/api/v1/auth/token",
        json={
            "username": username,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 200

    return {
        "Authorization":
            "Bearer " + response.json()["access_token"]
    }


def test_health(backend):

    client, _ = backend

    assert client.get("/health").status_code == 200


def test_valid_login(backend):

    client, _ = backend

    assert login(client, "analyst")


def test_invalid_login(backend):

    client, _ = backend

    response = client.post(
        "/api/v1/auth/token",
        json={
            "username": "analyst",
            "password": "incorrect",
        },
    )

    assert response.status_code == 401


def test_unauthenticated_access(backend):

    client, _ = backend

    assert client.get("/api/v1/models").status_code == 401


def test_current_user(backend):

    client, _ = backend

    response = client.get(
        "/api/v1/auth/me",
        headers=login(client, "analyst"),
    )

    assert response.json()["role"] == "analyst"


def test_analyst_cannot_create_user(backend):

    client, _ = backend

    response = client.post(
        "/api/v1/admin/users",
        headers=login(client, "analyst"),
        json={
            "username": "newuser",
            "password": PASSWORD,
            "role": "analyst",
        },
    )

    assert response.status_code == 403


def test_admin_can_create_user(backend):

    client, _ = backend

    response = client.post(
        "/api/v1/admin/users",
        headers=login(client, "admin"),
        json={
            "username": "newanalyst",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201


def test_explanation_endpoint(backend):

    client, _ = backend

    response = client.get(
        "/api/v1/explanations/malware",
        headers=login(client, "analyst"),
    )

    assert response.status_code == 200


def test_unknown_model(backend):

    client, _ = backend

    response = client.get(
        "/api/v1/explanations/unknown",
        headers=login(client, "analyst"),
    )

    assert response.status_code == 404


def test_deactivated_account(backend):

    _, auth = backend

    auth.create_user("temporary", PASSWORD)

    token = auth.authenticate("temporary", PASSWORD)

    auth.deactivate("temporary")

    with pytest.raises(AuthenticationError):
        auth.verify_token(token)

