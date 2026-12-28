
import json
import tarfile

import pytest

from deploy.recover import (
    checksum,
    recover,
    verify_restore,
)


@pytest.fixture
def restore_fixture(tmp_path):

    storage = tmp_path / "storage"

    snapshot = (
        storage / "restore_points/phase13_test"
    )

    snapshot.mkdir(parents=True)

    project = tmp_path / "project"

    package = project / "src/cyberlytics"

    package.mkdir(parents=True)

    (package / "__init__.py").touch()

    (project / "pyproject.toml").write_text(
        "[project]\nname = 'cyberlytics'\nversion = '0.1.0'\n"
    )

    archive = snapshot / "source.tar.gz"

    with tarfile.open(archive, "w:gz") as handle:

        handle.add(project, arcname="cyberlytics")

    metadata = {
        "restore_id": "phase13_test",
        "source_archive_sha256": checksum(archive),
        "tests_passed": 520,
        "overall_progress": 100,
        "restore_files": [{
            "relative_path": "source.tar.gz",
            "sha256": checksum(archive),
        }],
    }

    (snapshot / "restore_metadata.json").write_text(
        json.dumps(metadata)
    )

    (
        storage / "restore_points/latest.json"
    ).write_text(json.dumps(metadata))

    return storage, archive


def test_restore_verification(restore_fixture):

    storage, archive = restore_fixture

    metadata, verified = verify_restore(storage)

    assert verified == archive
    assert metadata["restore_id"] == "phase13_test"


def test_successful_recovery(restore_fixture, tmp_path):

    storage, archive = restore_fixture

    destination = tmp_path / "recovered"

    recover(storage, destination)

    assert (
        destination / "src/cyberlytics/__init__.py"
    ).is_file()


def test_overwrite_protection(restore_fixture, tmp_path):

    storage, archive = restore_fixture

    destination = tmp_path / "existing"

    destination.mkdir()

    with pytest.raises(FileExistsError):

        recover(storage, destination)


def test_corrupted_archive(restore_fixture):

    storage, archive = restore_fixture

    with archive.open("ab") as handle:
        handle.write(b"corruption")

    with pytest.raises(ValueError):

        verify_restore(storage)


def test_pointer_mismatch(restore_fixture):

    storage, archive = restore_fixture

    pointer = storage / "restore_points/latest.json"

    metadata = json.loads(pointer.read_text())

    metadata["tests_passed"] = 0

    pointer.write_text(json.dumps(metadata))

    with pytest.raises(ValueError):

        verify_restore(storage)
