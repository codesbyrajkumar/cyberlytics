
import pytest

from deploy.launch import build_environment


@pytest.fixture
def configuration(tmp_path):

    storage = tmp_path / "storage"
    storage.mkdir()

    return {
        "CYBERLYTICS_JWT_SECRET": "x" * 64,
        "CYBERLYTICS_STORAGE_ROOT": str(storage),
        "CYBERLYTICS_RUNTIME_ROOT": str(
            tmp_path / "runtime"
        ),
    }


def test_valid_configuration(configuration):

    env = build_environment(configuration)

    assert env["CYBERLYTICS_API_URL"] == (
        "http://127.0.0.1:8000"
    )


def test_short_secret(configuration):

    configuration["CYBERLYTICS_JWT_SECRET"] = "short"

    with pytest.raises(ValueError):
        build_environment(configuration)


def test_missing_secret(configuration):

    del configuration["CYBERLYTICS_JWT_SECRET"]

    with pytest.raises(ValueError):
        build_environment(configuration)


def test_missing_storage(configuration):

    configuration["CYBERLYTICS_STORAGE_ROOT"] += "_missing"

    with pytest.raises(ValueError):
        build_environment(configuration)


def test_runtime_separation(configuration):

    configuration["CYBERLYTICS_RUNTIME_ROOT"] = (
        configuration["CYBERLYTICS_STORAGE_ROOT"]
    )

    with pytest.raises(ValueError):
        build_environment(configuration)


def test_cpu_limits(configuration):

    env = build_environment(configuration)

    assert env["OMP_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "2"


def test_offline_mode(configuration):

    env = build_environment(configuration)

    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


def test_default_local_binding(configuration):

    env = build_environment(configuration)

    assert env["CYBERLYTICS_BIND_HOST"] == "127.0.0.1"


def test_invalid_binding(configuration):

    configuration["CYBERLYTICS_BIND_HOST"] = "invalid"

    with pytest.raises(ValueError):
        build_environment(configuration)


def test_container_binding(configuration):

    configuration["CYBERLYTICS_BIND_HOST"] = "0.0.0.0"

    env = build_environment(configuration)

    assert env["CYBERLYTICS_BIND_HOST"] == "0.0.0.0"
