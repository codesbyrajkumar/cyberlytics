
import os
import argparse

from getpass import getpass
from pathlib import Path

from cyberlytics.security.auth import AuthStore
from deploy.launch import build_environment


def provision_admin(values, username, password, confirmation):

    username = username.strip()

    if not username:
        raise ValueError("Username is required")

    if password != confirmation:
        raise ValueError("Passwords do not match")

    if len(password) < 12:
        raise ValueError(
            "Password must contain at least 12 characters"
        )

    env = build_environment(values)

    database = (
        Path(env["CYBERLYTICS_RUNTIME_ROOT"])
        / "auth.duckdb"
    )

    store = AuthStore(
        database,
        env["CYBERLYTICS_JWT_SECRET"],
    )

    store.create_user(
        username=username,
        password=password,
        role="admin",
    )


def main():

    parser = argparse.ArgumentParser(
        description="Create a Cyberlytics administrator"
    )

    parser.add_argument(
        "--username",
        default="admin",
    )

    args = parser.parse_args()

    password = getpass("Administrator password: ")
    confirmation = getpass("Confirm password: ")

    try:

        provision_admin(
            os.environ,
            args.username,
            password,
            confirmation,
        )

    except Exception:

        print(
            "Administrator creation failed. "
            "Check configuration, password requirements, "
            "and whether the account already exists."
        )

        return 1

    print("Administrator created successfully")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
