
from urllib.parse import urlsplit

import httpx


class APIError(Exception):

    def __init__(self, message, status=None):

        super().__init__(message)
        self.status = status


class APIClient:

    def __init__(
        self,
        base_url,
        token=None,
        transport=None,
    ):

        parsed = urlsplit(base_url)

        if (
            parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or not parsed.hostname
        ):
            raise ValueError("Invalid API URL")

        if parsed.scheme != "https":

            if (
                parsed.scheme != "http"
                or parsed.hostname not in (
                    "127.0.0.1", "localhost", "::1"
                )
            ):
                raise ValueError("Use HTTPS or a local API")

        self.base_url = base_url.rstrip("/")
        self.token = token
        self.transport = transport

    def request(self, method, path, params=None, payload=None):

        if path != "/health" and not path.startswith("/api/v1/"):

            raise ValueError("Invalid API endpoint")

        headers = {}

        if self.token:

            headers["Authorization"] = f"Bearer {self.token}"

        try:

            with httpx.Client(
                base_url=self.base_url,
                headers=headers,
                timeout=60,
                follow_redirects=False,
                transport=self.transport,
            ) as client:

                response = client.request(
                    method,
                    path,
                    params=params,
                    json=payload,
                )

        except httpx.RequestError as error:

            raise APIError(
                "Cannot connect to Cyberlytics backend"
            ) from error

        if response.status_code >= 400:

            messages = {
                400: "Invalid request",
                401: "Invalid credentials or expired session",
                403: "Access denied",
                404: "Record not found",
                413: "Request exceeds the permitted size",
                422: "Input validation failed",
                429: "Request limit exceeded. Try again shortly.",
                503: "Service unavailable",
            }

            raise APIError(
                messages.get(
                    response.status_code,
                    "Backend request failed",
                ),
                response.status_code,
            )

        try:
            return response.json()

        except ValueError as error:
            raise APIError("Invalid backend response") from error

    def get(self, path, params=None):

        return self.request(
            "GET",
            path,
            params=params,
        )

    def post(self, path, payload):

        return self.request(
            "POST",
            path,
            payload=payload,
        )

    def login(self, username, password):

        result = self.post(
            "/api/v1/auth/token",
            {
                "username": username,
                "password": password,
            },
        )

        self.token = result["access_token"]

        return self.token

