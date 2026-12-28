
import httpx
import pytest

from dashboard.client import APIClient, APIError
from dashboard.views import parse_payload


def test_login():

    def handler(request):

        assert request.url.path == "/api/v1/auth/token"

        return httpx.Response(
            200,
            json={"access_token": "synthetic-test-token"},
        )

    client = APIClient(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )

    assert client.login("test", "password") == "synthetic-test-token"


def test_bearer_authentication():

    def handler(request):

        assert (
            request.headers["Authorization"]
            == "Bearer synthetic-test-token"
        )

        return httpx.Response(200, json={"models": []})

    client = APIClient(
        "http://127.0.0.1:8000",
        token="synthetic-test-token",
        transport=httpx.MockTransport(handler),
    )

    assert client.get("/api/v1/models") == {"models": []}


def test_unauthorized():

    client = APIClient(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(401)
        ),
    )

    with pytest.raises(APIError) as error:

        client.get("/api/v1/models")

    assert error.value.status == 401


def test_insecure_remote_url():

    with pytest.raises(ValueError):

        APIClient("http://untrusted.example")


def test_json_payload():

    assert parse_payload('{"vectors": [[1, 2]]}') == {
        "vectors": [[1, 2]]
    }


def test_invalid_payload():

    with pytest.raises(ValueError):

        parse_payload("[1, 2, 3]")


def test_invalid_endpoint():

    client = APIClient("http://127.0.0.1:8000")

    with pytest.raises(ValueError):

        client.get("/unexpected")

