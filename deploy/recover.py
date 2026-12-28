import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile

from pathlib import Path, PurePosixPath


def checksum(path):

    with Path(path).open("rb") as handle:

        return hashlib.file_digest(
            handle,
            "sha256",
        ).hexdigest()


def verify_restore(storage, pointer=None):

    storage = Path(storage).resolve()

    pointer = (
        Path(pointer)
        if pointer is not None
        else storage / "restore_points/latest.json"
    )

    metadata = json.loads(pointer.read_text())

    restore_id = metadata["restore_id"]

    if (
        Path(restore_id).name != restore_id
        or not restore_id.startswith("phase")
    ):
        raise ValueError("Invalid restore identifier")

    snapshot = (
        storage / "restore_points" / restore_id
    ).resolve()

    if not snapshot.is_relative_to(storage):
        raise ValueError("Invalid restore location")

    recorded = json.loads(
        (snapshot / "restore_metadata.json").read_text()
    )

    if recorded != metadata:
        raise ValueError("Restore pointer mismatch")

    archive = snapshot / "source.tar.gz"

    if checksum(archive) != metadata["source_archive_sha256"]:
        raise ValueError("Source archive checksum mismatch")

    for entry in metadata.get("restore_files", []):

        relative = Path(entry["relative_path"])

        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid restore file path")

        candidates = [
            snapshot / relative,
            storage / relative,
        ]

        path = next(
            (
                candidate.resolve()
                for candidate in candidates
                if candidate.is_file()
                and candidate.resolve().is_relative_to(storage)
            ),
            None,
        )

        if path is None:
            raise FileNotFoundError(str(relative))

        if checksum(path) != entry["sha256"]:
            raise ValueError(
                f"Checksum mismatch: {relative}"
            )

    return metadata, archive


def recover(storage, destination, pointer=None):

    destination = Path(destination).resolve()

    if destination.exists():
        raise FileExistsError(
            "Destination already exists; recovery will not overwrite it"
        )

    metadata, archive = verify_restore(
        storage,
        pointer,
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="cyberlytics_restore_",
        dir=destination.parent,
    ) as temporary:

        temporary = Path(temporary)

        with tarfile.open(archive, "r:gz") as source:

            members = source.getmembers()

            for member in members:

                name = PurePosixPath(member.name)

                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError(
                        "Unsafe archive entry"
                    )

            source.extractall(
                temporary,
                members=members,
                filter="data",
            )

        candidates = [
            path.parent
            for path in temporary.rglob("pyproject.toml")
            if (
                path.parent
                / "src/cyberlytics/__init__.py"
            ).is_file()
        ]

        if len(candidates) != 1:
            raise ValueError(
                "Unable to identify a unique project root"
            )

        shutil.move(
            str(candidates[0]),
            str(destination),
        )

    return metadata


def main():

    parser = argparse.ArgumentParser(
        description="Recover Cyberlytics from Google Drive"
    )

    parser.add_argument(
        "--storage",
        required=True,
    )

    parser.add_argument(
        "--destination",
        default="/content/cyberlytics",
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.verify_only:

        metadata, archive = verify_restore(args.storage)

    else:

        metadata = recover(
            args.storage,
            args.destination,
        )

        print("Project restored:", args.destination)

    print("Restore ID:", metadata["restore_id"])
    print("Tests at checkpoint:", metadata["tests_passed"])
    print("Progress:", metadata["overall_progress"])
    print("Recovery integrity: VERIFIED")


if __name__ == "__main__":
    main()
