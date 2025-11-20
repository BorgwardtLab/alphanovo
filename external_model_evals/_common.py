"""Shared helpers for the external model evaluation CLIs."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from loguru import logger

LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(slots=True)
class EvalRunConfig:
    """Shared configuration for running external-model evaluations."""

    pred_dir: str
    mgf_dir: str
    output: str
    export_tokenized_only: bool = False
    export_tokenized_with_metrics: bool = False
    output_tokenized: str | None = None
    log_level: str = "INFO"


def normalize_log_level(level: str) -> str:
    """Normalize and validate a log level string."""
    normalized = level.upper()
    if normalized not in LOG_LEVELS:
        raise ValueError(f"Invalid log level '{level}'. Choose one of: {', '.join(LOG_LEVELS)}")
    return normalized


def configure_logger(level: str) -> None:
    """Configure loguru to respect the requested log level."""
    logger.remove()
    logger.add(sys.stderr, level=level)


def require_tokenized_output(
    *,
    export_tokenized_only: bool,
    export_tokenized_with_metrics: bool,
    output_tokenized: str | None,
    on_error: Callable[[str], None],
) -> None:
    """Ensure the user provided an output file for tokenized exports."""
    if (export_tokenized_only or export_tokenized_with_metrics) and not output_tokenized:
        on_error("--output-tokenized is required when exporting tokenized predictions")
