
import os

import pytest

from deploy.configure import create_environment_file
from deploy.provision_admin import provision_admin


@pytest.fixture
def storage(tmp_path):

    root = tmp_path / "storage"

    (root / "restore_points").mkdir(
        parents=True
    )

    (
        root / "restore_points/latest.json"
    ).write_text("{}")

    return root


def test_configuration_generation(storage, tmp_path):

    destination = tmp_path / ".env"

    create_environment_file(
        storage,
        destination,
    )

    content = destination.read_text()

    assert "CYBERLYTICS_HOST_STORAGE=" in content
    assert "CYBERLYTICS_JWT_SECRET=" in content


def test_configuration_permissions(storage, tmp_path):

    destination = tmp_path / ".env"

    create_environment_file(
        storage,
        destination,
    )

    assert os.stat(destination).st_mode & 0o777 == 0o600


def test_configuration_overwrite_protection(storage, tmp_path):

    destination = tmp_path / ".env"

    create_environment_file(storage, destination)

    original = destination.read_text()

    with pytest.raises(FileExistsError):

        create_environment_file(storage, destination)

    assert destination.read_text() == original


def test_invalid_storage(tmp_path):

    with pytest.raises(ValueError):

        create_environment_file(
            tmp_path / "missing",
            tmp_path / ".env",
        )


def test_password_mismatch():

    with pytest.raises(ValueError):

        provision_admin(
            {},
            "admin",
            "long-password-one",
            "long-password-two",
        )


def test_short_password():

    with pytest.raises(ValueError):

        provision_admin(
            {},
            "admin",
            "short",
            "short",
        )


def test_empty_username():

    with pytest.raises(ValueError):

        provision_admin(
            {},
            "",
            "long-password-test",
            "long-password-test",
        )


def test_real_administrator_creation(storage, tmp_path):

    runtime = tmp_path / "runtime"

    configuration = {
        "CYBERLYTICS_STORAGE_ROOT": str(storage),
        "CYBERLYTICS_RUNTIME_ROOT": str(runtime),
        "CYBERLYTICS_JWT_SECRET": "x" * 64,
    }

    provision_admin(
        configuration,
        "research_admin",
        "test-password-123456",
        "test-password-123456",
    )

    assert (runtime / "auth.duckdb").is_file()
