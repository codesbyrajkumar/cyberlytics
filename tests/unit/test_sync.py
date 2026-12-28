
import pytest

from cyberlytics.storage.manager import StorageManager
from cyberlytics.storage.sync import SourceSync


@pytest.fixture
def environment(tmp_path):

    project = tmp_path / "project"
    project.mkdir()

    (project / "src").mkdir()

    (project / "src" / "example.py").write_text(
        "VALUE = 42\n"
    )

    (project / "README.md").write_text(
        "# Cyberlytics"
    )

    storage = StorageManager(
        tmp_path / "storage"
    )

    return project, storage


def test_backup_creation(environment):

    project, storage = environment

    sync = SourceSync(project, storage)

    metadata = sync.backup()

    assert storage.exists(metadata["path"])


def test_backup_integrity(environment):

    project, storage = environment

    metadata = SourceSync(
        project, storage
    ).backup()

    assert storage.verify(
        metadata["path"],
        metadata["sha256"],
    )


def test_latest_backup(environment):

    project, storage = environment

    sync = SourceSync(project, storage)

    metadata = sync.backup()

    assert sync.latest() == metadata


def test_restore(environment, tmp_path):

    project, storage = environment

    SourceSync(project, storage).backup()

    destination = tmp_path / "restored"

    SourceSync(destination, storage).restore()

    assert (
        destination / "src/example.py"
    ).read_text() == "VALUE = 42\n"


def test_corrupted_backup(environment, tmp_path):

    project, storage = environment

    metadata = SourceSync(
        project, storage
    ).backup()

    storage.write_bytes(
        metadata["path"],
        b"corrupted",
    )

    with pytest.raises(IOError):

        SourceSync(
            tmp_path / "restored",
            storage,
        ).restore()


def test_restore_existing_project(environment):

    project, storage = environment

    sync = SourceSync(project, storage)

    sync.backup()

    with pytest.raises(FileExistsError):
        sync.restore()


def test_missing_backup(environment, tmp_path):

    _, storage = environment

    with pytest.raises(FileNotFoundError):

        SourceSync(
            tmp_path / "restored",
            storage,
        ).restore()


def test_excluded_files(environment, tmp_path):

    project, storage = environment

    cache = project / "src/__pycache__"
    cache.mkdir()

    (cache / "test.pyc").write_bytes(b"cache")

    (project / ".env").write_text("SECRET=test")

    SourceSync(project, storage).backup()

    destination = tmp_path / "restored"

    SourceSync(destination, storage).restore()

    assert not (
        destination / "src/__pycache__"
    ).exists()

    assert not (destination / ".env").exists()
