
import json

from cyberlytics.core.config import load_config
from cyberlytics.core.logging import (
    configure_logging,
    get_logger,
)


def test_persistent_logging(tmp_path):

    settings = load_config()

    settings.storage.root = tmp_path

    root_logger = configure_logging(settings)

    logger = get_logger("test")

    try:
        logger.info("Foundation test message")

        path = tmp_path / "logs/cyberlytics.jsonl"

        assert path.exists()

        record = json.loads(
            path.read_text().splitlines()[-1]
        )

        assert record["level"] == "INFO"
        assert record["message"] == "Foundation test message"

    finally:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            handler.close()
