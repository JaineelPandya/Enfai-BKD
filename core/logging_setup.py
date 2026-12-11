"""
app/core/logging_setup.py — process-wide logging configuration.

Previously duplicated ad hoc: main_api.py configured a root file handler
while utils/logger.py (used by all the crawler-side services) configured a
*second*, independent logger hierarchy writing to logs/crawler.log. Both
still work here, but are now called out explicitly so it's clear there are
two intentional log files: logs/server.log (API request/response lifecycle)
and logs/crawler.log (ingestion pipelines, via app.utils.logger.get_logger).
"""
import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler

_LOGGING_CONFIGURED = False


def setup_logging(log_dir: str = "logs") -> None:
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    _LOGGING_CONFIGURED = True

    os.makedirs(log_dir, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_h = RotatingFileHandler(
        f"{log_dir}/server.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_h.setFormatter(fmt)

    console_h = logging.StreamHandler()
    console_h.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_h)
    root.addHandler(console_h)

    root.info("Server starting at %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
