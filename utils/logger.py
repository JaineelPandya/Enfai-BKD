import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config.settings import settings

LOG_DIR = Path(settings.log_dir)
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "crawler.log"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    # Clear existing handlers to ensure consistent logging configuration
    if logger.handlers:
        logger.handlers.clear()

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    handler = RotatingFileHandler(LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5)
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # BUG FIX: crawler logger previously wrote ONLY to logs/crawler.log with
    # no console handler, so `python -m app.ingestion...` scripts run
    # interactively printed nothing via logger.* calls (only via print()).
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    logger.propagate = False
    return logger
