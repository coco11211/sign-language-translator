"""Logging configuration for the sign language translator."""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger

from ..config.settings import get_settings


def setup_logging(log_file: Optional[str] = None) -> None:
    """
    Configure logging for the application.

    Args:
        log_file: Optional log file path. If None, uses default from settings.
    """
    settings = get_settings()
    settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Add console handler with color
    logger.add(
        sys.stderr,
        format=settings.LOG_FORMAT,
        level=settings.LOG_LEVEL,
        colorize=True,
    )

    # Add file handler
    if log_file is None:
        log_file = settings.LOGS_DIR / "sign_language_translator.log"

    logger.add(
        log_file,
        format=settings.LOG_FORMAT,
        level=settings.LOG_LEVEL,
        rotation="10 MB",
        retention="30 days",
        compression="zip",
    )

    logger.info("Logging initialized")


def get_logger(name: str):
    """
    Get a logger instance.

    Args:
        name: Logger name (typically __name__ of the module)

    Returns:
        Logger instance
    """
    return logger.bind(name=name)
