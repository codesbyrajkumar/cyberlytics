
import pytest

from cyberlytics.storage.manager import StorageManager
from cyberlytics.storage.manifest import ManifestRegistry
from cyberlytics.storage.checkpoint import CheckpointManager


@pytest.fixture
def storage(tmp_path):
    return StorageManager(tmp_path)


def test_write_read_bytes(storage):

    storage.write_bytes("test.bin", b"cyberlytics")

    assert storage.read_bytes("test.bin") == b"cyberlytics"


def test_json_roundtrip(storage):

    payload = {"project": "Cyberlytics"}

    storage.write_json("test.json", payload)

    assert storage.read_json("test.json") == payload


def test_directory_creation(storage):

    path = storage.mkdir("data/raw")

    assert path.is_dir()


def test_path_traversal(storage):

    with pytest.raises(ValueError):
        storage.resolve("../outside.txt")


def test_absolute_path(storage):

    with pytest.raises(ValueError):
        storage.resolve("/etc/passwd")


def test_checksum(storage):

    storage.write_bytes("test.bin", b"test")

    checksum = storage.checksum("test.bin")

    assert len(checksum) == 64
    assert storage.verify("test.bin", checksum)


def test_corrupted_file(storage):

    storage.write_bytes("test.bin", b"original")

    checksum = storage.checksum("test.bin")

    storage.write_bytes("test.bin", b"modified")

    assert not storage.verify("test.bin", checksum)


def test_copy_file(storage, tmp_path):

    source = tmp_path / "source.txt"
    source.write_text("Cyberlytics")

    storage.copy_from(source, "copied.txt")

    assert storage.read_bytes(
        "copied.txt"
    ) == b"Cyberlytics"


def test_manifest_registration(storage):

    storage.write_bytes("model.bin", b"model")

    registry = ManifestRegistry(storage)

    manifest = registry.register(
        "model.bin",
        category="model",
    )

    assert manifest.size_bytes == 5
    assert registry.verify(manifest.artifact_id)


def test_manifest_listing(storage):

    storage.write_bytes("model.bin", b"model")

    registry = ManifestRegistry(storage)

    registry.register("model.bin", category="model")

    assert len(registry.list_artifacts()) == 1


def test_manifest_corruption(storage):

    storage.write_bytes("model.bin", b"original")

    registry = ManifestRegistry(storage)

    manifest = registry.register(
        "model.bin",
        category="model",
    )

    storage.write_bytes("model.bin", b"modified")

    assert not registry.verify(manifest.artifact_id)


def test_checkpoint_save_load(storage):

    manager = CheckpointManager(storage)

    manager.save("training", "running", 50)

    checkpoint = manager.load("training")

    assert checkpoint.progress == 50
    assert checkpoint.status == "running"


def test_checkpoint_completion(storage):

    manager = CheckpointManager(storage)

    manager.save("training", "completed", 100)

    assert manager.is_completed("training")


def test_missing_checkpoint(storage):

    manager = CheckpointManager(storage)

    assert manager.load("missing") is None
    assert not manager.is_completed("missing")


def test_invalid_checkpoint_progress(storage):

    manager = CheckpointManager(storage)

    with pytest.raises(ValueError):
        manager.save("training", "running", 120)


def test_invalid_completed_checkpoint(storage):

    manager = CheckpointManager(storage)

    with pytest.raises(ValueError):
        manager.save("training", "completed", 50)


def test_invalid_checkpoint_name(storage):

    manager = CheckpointManager(storage)

    with pytest.raises(ValueError):
        manager.save("../training", "running", 50)


def test_checkpoint_listing(storage):

    manager = CheckpointManager(storage)

    manager.save("ingestion", "completed", 100)
    manager.save("training", "running", 50)

    assert len(manager.list_checkpoints()) == 2
