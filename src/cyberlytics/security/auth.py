
import re
import uuid
import threading

from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import jwt

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, InvalidHashError


class AuthenticationError(Exception):
    pass


class AuthStore:

    ROLES = ("admin", "analyst")

    def __init__(
        self,
        database_path,
        secret,
        token_minutes=30,
    ):

        if len(secret.encode()) < 32:
            raise ValueError("JWT secret is too short")

        if not 1 <= token_minutes <= 60:
            raise ValueError("Invalid token lifetime")

        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.secret = secret
        self.token_minutes = token_minutes
        self.lock = threading.RLock()

        self.hasher = PasswordHasher(
            time_cost=3,
            memory_cost=65536,
            parallelism=2,
        )

        self.dummy_hash = self.hasher.hash(
            uuid.uuid4().hex
        )

        with self.lock, self._connect() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    username VARCHAR PRIMARY KEY,
                    password_hash VARCHAR NOT NULL,
                    role VARCHAR NOT NULL
                        CHECK (role IN ('admin', 'analyst')),
                    active BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

        self.database_path.chmod(0o600)

    def _connect(self):
        return duckdb.connect(str(self.database_path))

    @staticmethod
    def _normalize(username):
        return username.strip().lower()

    def create_user(self, username, password, role="analyst"):

        username = self._normalize(username)

        if not re.fullmatch(
            r"[a-z0-9][a-z0-9_.-]{2,63}",
            username,
        ):
            raise ValueError("Invalid username")

        if not 12 <= len(password) <= 256:
            raise ValueError("Password must have 12–256 characters")

        if role not in self.ROLES:
            raise ValueError("Invalid role")

        password_hash = self.hasher.hash(password)

        try:

            with self.lock, self._connect() as connection:

                connection.execute(
                    """
                    INSERT INTO users
                    (username, password_hash, role)
                    VALUES (?, ?, ?)
                    """,
                    [username, password_hash, role],
                )

        except duckdb.ConstraintException as error:

            raise ValueError("Username already exists") from error

        return {
            "username": username,
            "role": role,
            "active": True,
        }

    def authenticate(self, username, password):

        username = self._normalize(username)

        if len(password) > 256:
            return None

        with self.lock, self._connect() as connection:

            row = connection.execute(
                """
                SELECT username, password_hash, role, active
                FROM users
                WHERE username = ?
                """,
                [username],
            ).fetchone()

        stored_hash = (
            row[1] if row is not None else self.dummy_hash
        )

        try:

            valid = self.hasher.verify(stored_hash, password)

        except (VerificationError, InvalidHashError):

            valid = False

        if not valid or row is None or not row[3]:
            return None

        now = datetime.now(timezone.utc)

        return jwt.encode(
            {
                "sub": row[0],
                "iat": now,
                "exp": now + timedelta(minutes=self.token_minutes),
                "iss": "cyberlytics",
                "aud": "cyberlytics-api",
                "jti": uuid.uuid4().hex,
            },
            self.secret,
            algorithm="HS256",
        )

    def get_user(self, username):

        with self.lock, self._connect() as connection:

            row = connection.execute(
                """
                SELECT username, role, active
                FROM users
                WHERE username = ?
                """,
                [username],
            ).fetchone()

        if row is None:
            return None

        return {
            "username": row[0],
            "role": row[1],
            "active": bool(row[2]),
        }

    def verify_token(self, token):

        if len(token) > 4096:
            raise AuthenticationError("Invalid token")

        try:

            payload = jwt.decode(
                token,
                self.secret,
                algorithms=["HS256"],
                issuer="cyberlytics",
                audience="cyberlytics-api",
                options={
                    "require": [
                        "sub", "exp", "iat", "iss", "aud", "jti"
                    ]
                },
            )

        except jwt.InvalidTokenError as error:

            raise AuthenticationError("Invalid token") from error

        user = self.get_user(payload["sub"])

        if user is None or not user["active"]:
            raise AuthenticationError("Inactive account")

        return user

    def deactivate(self, username):

        with self.lock, self._connect() as connection:

            connection.execute(
                "UPDATE users SET active = FALSE WHERE username = ?",
                [self._normalize(username)],
            )
