
import os
import secrets
import argparse

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_environment_file(storage, destination):

    storage = Path(storage).expanduser().resolve()

    destination = Path(destination)

    if not storage.is_dir():
        raise ValueError("Storage directory does not exist")

    if not (
        storage / "restore_points/latest.json"
    ).is_file():
        raise ValueError("Cyberlytics restore pointer missing")

    storage_text = str(storage)

    if any(
        character in storage_text
        for character in ("'", "\n", "\r")
    ):
        raise ValueError("Unsupported storage path")

    secret = secrets.token_urlsafe(48)

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL

    descriptor = os.open(
        destination,
        flags,
        0o600,
    )

    with os.fdopen(descriptor, "w") as handle:

        handle.write(
            f"CYBERLYTICS_HOST_STORAGE='{storage_text}'\n"
        )

        handle.write(
            f"CYBERLYTICS_JWT_SECRET={secret}\n"
        )

    return destination


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--storage",
        required=True,
    )

    args = parser.parse_args()

    try:

        create_environment_file(
            args.storage,
            PROJECT_ROOT / ".env",
        )

    except FileExistsError:

        print("Existing configuration retained")

        return 1

    print("Private deployment configuration created")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
