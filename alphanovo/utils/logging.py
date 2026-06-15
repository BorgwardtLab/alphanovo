"""Shared loguru configuration for alphanovo CLIs and scripts."""

import sys
from pathlib import Path

from loguru import logger

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)


def configure_logging(log_path: Path | None = None, level: str = "INFO") -> None:
    """Route loguru output to stdout, and optionally to a rotating file.

    Replaces loguru's default stderr sink with a stdout sink using a shared
    format, per the project convention that logs go to standard output. Pass
    ``log_path`` to additionally write to a file.

    Parameters
    ----------
    log_path : pathlib.Path | None
        Destination log file. When given, logs are also written here with
        50 MB rotation. ``None`` disables the file sink.
    level : str
        Minimum log level for both sinks (default: ``"INFO"``).

    Example
    -------
    >>> from alphanovo.utils.logging import configure_logging
    >>> configure_logging()  # doctest: +SKIP
    """
    logger.remove()
    logger.add(sys.stdout, level=level, format=LOG_FORMAT)
    if log_path is not None:
        logger.add(log_path, level=level, rotation="50 MB")
