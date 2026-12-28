
import os
import random

from cyberlytics.core.config import load_config
from cyberlytics.core.runtime import (
    configure_runtime,
    resource_snapshot,
)


def test_resource_snapshot():

    snapshot = resource_snapshot()

    assert snapshot["total_ram_gb"] > 0
    assert snapshot["cpu_threads"] >= 1
    assert snapshot["process_ram_gb"] >= 0


def test_cpu_configuration():

    settings = load_config()

    configure_runtime(settings)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    assert os.environ["OMP_NUM_THREADS"] == str(
        settings.compute.threads
    )


def test_reproducible_seed():

    settings = load_config()

    configure_runtime(settings)
    first = random.random()

    configure_runtime(settings)
    second = random.random()

    assert first == second
