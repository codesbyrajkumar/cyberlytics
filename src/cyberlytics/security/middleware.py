
import json
import logging
import threading
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

from starlette.responses import JSONResponse


class LocalSecurityMiddleware:

    def __init__(
        self,
        app,
        request_limit=120,
        login_limit=15,
        max_body_bytes=1048576,
        audit_path=None,
    ):

        self.app = app
        self.request_limit = request_limit
        self.login_limit = login_limit
        self.max_body_bytes = max_body_bytes

        self.audit_path = (
            Path(audit_path)
            if audit_path is not None
            else None
        )

        self.lock = threading.RLock()
        self.counters = {}
        self.window = None

    def allowed(self, scope):

        window = int(time.monotonic() // 60)

        client = scope.get("client")
        host = client[0] if client else "unknown"

        login = scope.get("path") == "/api/v1/auth/token"

        key = (host, "login" if login else "general")

        limit = (
            self.login_limit
            if login
            else self.request_limit
        )

        with self.lock:

            if self.window != window:

                self.counters.clear()
                self.window = window

            if key not in self.counters and len(self.counters) >= 2048:
                return False

            count = self.counters.get(key, 0)

            if count >= limit:
                return False

            self.counters[key] = count + 1

            return True

    def audit(self, scope, status, request_id, started):

        if self.audit_path is None:
            return

        route = scope.get("route")

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "method": scope.get("method"),
            "route": getattr(route, "path", "unmatched"),
            "status": status,
            "duration_ms": round(
                (time.perf_counter() - started) * 1000,
                3,
            ),
        }

        try:

            with self.lock:

                self.audit_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                if (
                    self.audit_path.exists()
                    and self.audit_path.stat().st_size > 5_000_000
                ):

                    self.audit_path.replace(
                        self.audit_path.with_suffix(".previous")
                    )

                with self.audit_path.open("a") as file:

                    file.write(json.dumps(record) + "\n")

                self.audit_path.chmod(0o600)

        except OSError:

            logging.getLogger(__name__).error(
                "Audit log write failed"
            )

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":

            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        request_id = uuid.uuid4().hex
        status = 500

        async def protected_send(message):

            nonlocal status

            if message["type"] == "http.response.start":

                status = message["status"]

                headers = list(message.get("headers", []))

                headers.extend([
                    (b"x-request-id", request_id.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"cache-control", b"no-store"),
                ])

                message["headers"] = headers

            await send(message)

        try:

            if not self.allowed(scope):

                response = JSONResponse(
                    {"detail": "Rate limit exceeded"},
                    status_code=429,
                    headers={"Retry-After": "60"},
                )

                await response(scope, receive, protected_send)
                return

            chunks = []
            size = 0

            while True:

                message = await receive()

                if message["type"] == "http.disconnect":
                    return

                body = message.get("body", b"")

                size += len(body)

                if size > self.max_body_bytes:

                    response = JSONResponse(
                        {"detail": "Request body too large"},
                        status_code=413,
                    )

                    await response(scope, receive, protected_send)
                    return

                chunks.append(body)

                if not message.get("more_body", False):
                    break

            delivered = False

            async def replay():

                nonlocal delivered

                if not delivered:

                    delivered = True

                    return {
                        "type": "http.request",
                        "body": b"".join(chunks),
                        "more_body": False,
                    }

                return await receive()

            await self.app(
                scope,
                replay,
                protected_send,
            )

        finally:

            self.audit(
                scope,
                status,
                request_id,
                started,
            )
