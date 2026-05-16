"""Tiny structured logger used across model-viewer.

Wraps the stdlib logging module with a consistent format. Keeps the dependency
graph empty so it can be imported anywhere without cycles.
"""

from __future__ import annotations

import logging
import os
import sys

_LOGGERS: dict[str, logging.Logger] = {}


def get_logger(name: str) -> logging.Logger:
    """Return a process-wide logger with a uniform format.

    Level controlled by ``MODEL_VIEWER_LOG_LEVEL`` (default: INFO).
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    level = os.environ.get("MODEL_VIEWER_LOG_LEVEL", "INFO").upper()
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    _LOGGERS[name] = logger
    return logger
