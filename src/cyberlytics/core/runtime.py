
import os
import random
import shutil
from pathlib import Path

import numpy as np
import psutil

from cyberlytics.core.config import Settings


def configure_runtime(settings: Settings) -> None:

    threads = str(settings.compute.threads)

    variables = [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ]

    for variable in variables:
        os.environ[variable] = threads

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if settings.compute.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    random.seed(settings.project.random_seed)
    np.random.seed(settings.project.random_seed)


def resource_snapshot(
    path: str | Path = ".",
) -> dict:

    memory = psutil.virtual_memory()
    process = psutil.Process()
    disk = shutil.disk_usage(path)

    return {
        "cpu_threads": psutil.cpu_count(logical=True),
        "total_ram_gb": round(memory.total / 1024**3, 3),
        "available_ram_gb": round(
            memory.available / 1024**3, 3
        ),
        "process_ram_gb": round(
            process.memory_info().rss / 1024**3, 3
        ),
        "free_disk_gb": round(disk.free / 1024**3, 3),
    }


def validate_resources(
    settings: Settings,
    minimum_free_ram_gb: float = 1.0,
    minimum_free_disk_gb: float = 2.0,
) -> dict:

    resources = resource_snapshot(
        settings.storage.local_root
    )

    if resources["available_ram_gb"] < minimum_free_ram_gb:
        raise MemoryError("Insufficient available RAM")

    if resources["free_disk_gb"] < minimum_free_disk_gb:
        raise RuntimeError("Insufficient local disk space")

    if (
        resources["process_ram_gb"]
        > settings.compute.max_memory_gb
    ):
        raise MemoryError("Process memory budget exceeded")

    return resources
