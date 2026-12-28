
import json

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from cyberlytics.security.middleware import (
    LocalSecurityMiddleware,
)


def build_app(audit_path=None):

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.post("/api/v1/auth/token")
    async def login(request: Request):
        return {"received": len(await request.body())}

    app.add_middleware(
        LocalSecurityMiddleware,
        request_limit=10,
        login_limit=2,
        max_body_bytes=64,
        audit_path=audit_path,
    )

    return app


def test_login_rate_limit():

    with TestClient(build_app()) as client:

        assert client.post("/api/v1/auth/token").status_code == 200

        assert client.post("/api/v1/auth/token").status_code == 200

        assert client.post("/api/v1/auth/token").status_code == 429


def test_body_limit():

    with TestClient(build_app()) as client:

        response = client.post(
            "/api/v1/auth/token",
            content=b"x" * 65,
        )

        assert response.status_code == 413


def test_security_headers():

    with TestClient(build_app()) as client:

        response = client.get("/health")

        assert response.headers["x-content-type-options"] == "nosniff"
        assert "x-request-id" in response.headers


def test_audit_logging(tmp_path):

    path = tmp_path / "audit.jsonl"

    with TestClient(build_app(path)) as client:

        client.get("/health")

    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    assert len(records) == 1
    assert records[0]["status"] == 200


def test_audit_does_not_record_password(tmp_path):

    path = tmp_path / "audit.jsonl"

    with TestClient(build_app(path)) as client:

        client.post(
            "/api/v1/auth/token",
            content="synthetic-secret-password",
        )

    assert "synthetic-secret-password" not in path.read_text()

