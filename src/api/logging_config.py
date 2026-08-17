"""Logging setup for the API (Week 4, Day 6-7).

Logs go to both stdout (so `docker logs` / uvicorn output shows them) and a
rotating file under LOGS_DIR, so a long-running container doesn't grow an
unbounded log file.
"""

import logging
import logging.handlers

from src.common.config import LOGS_DIR

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    if root.handlers:
        # Already configured (e.g. re-imported under the reload server) - don't duplicate handlers.
        return

    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        LOGS_DIR / "api.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
