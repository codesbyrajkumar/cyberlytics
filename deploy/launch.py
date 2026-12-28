
import os
import sys
import time
import signal
import subprocess

from pathlib import Path
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_environment(values):

    env = dict(values)

    secret = env.get("CYBERLYTICS_JWT_SECRET", "")

    if len(secret) < 32:
        raise ValueError(
            "JWT secret must contain at least 32 characters"
        )

    storage_value = env.get("CYBERLYTICS_STORAGE_ROOT")
    runtime_value = env.get("CYBERLYTICS_RUNTIME_ROOT")

    if not storage_value or not runtime_value:
        raise ValueError("Storage and runtime paths are required")

    storage = Path(storage_value).resolve()
    runtime = Path(runtime_value).resolve()

    if not storage.is_dir():
        raise ValueError("Persistent storage is unavailable")

    if (
        runtime.is_relative_to(storage)
        or runtime.is_relative_to(PROJECT_ROOT)
        or storage.is_relative_to(runtime)
    ):
        raise ValueError(
            "Runtime must be separate from source and artifact storage"
        )

    runtime.mkdir(parents=True, exist_ok=True)

    host = env.get(
        "CYBERLYTICS_BIND_HOST",
        "127.0.0.1",
    )

    if host not in {"127.0.0.1", "0.0.0.0"}:
        raise ValueError("Invalid bind host")

    env.update({
        "CYBERLYTICS_STORAGE_ROOT": str(storage),
        "CYBERLYTICS_RUNTIME_ROOT": str(runtime),
        "CYBERLYTICS_BIND_HOST": host,
        "CYBERLYTICS_API_URL": "http://127.0.0.1:8000",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": (
            f"{PROJECT_ROOT / 'src'}:{PROJECT_ROOT}"
        ),
    })

    return env


def wait_for_service(process, url, timeout=180):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if process.poll() is not None:
            raise RuntimeError("Service exited unexpectedly")

        try:
            with urlopen(url, timeout=3) as response:

                if response.status == 200:
                    return

        except OSError:
            pass

        time.sleep(1)

    raise TimeoutError("Service readiness timeout")


def main():

    env = build_environment(os.environ)

    host = env["CYBERLYTICS_BIND_HOST"]

    processes = []

    def shutdown(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    try:

        backend = subprocess.Popen(
            [
                sys.executable,
                "-m", "uvicorn",
                "cyberlytics.api.bootstrap:create_local_app",
                "--factory",
                "--host", host,
                "--port", "8000",
                "--no-access-log",
            ],
            cwd=PROJECT_ROOT,
            env=env,
        )

        processes.append(backend)

        wait_for_service(
            backend,
            "http://127.0.0.1:8000/openapi.json",
        )

        frontend = subprocess.Popen(
            [
                sys.executable,
                "-m", "streamlit",
                "run", str(PROJECT_ROOT / "dashboard/app.py"),
                "--server.address", host,
                "--server.port", "8501",
                "--server.headless", "true",
                "--browser.gatherUsageStats", "false",
            ],
            cwd=PROJECT_ROOT / "dashboard",
            env=env,
        )

        processes.append(frontend)

        wait_for_service(
            frontend,
            "http://127.0.0.1:8501/",
        )

        print("Cyberlytics services ready", flush=True)

        while all(p.poll() is None for p in processes):
            time.sleep(1)

        return 1

    except KeyboardInterrupt:

        return 0

    finally:

        for process in processes:

            if process.poll() is None:
                process.terminate()

        for process in processes:

            try:
                process.wait(timeout=15)

            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    sys.exit(main())
