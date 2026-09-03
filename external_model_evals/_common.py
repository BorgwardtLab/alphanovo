"""Shared helpers for the external model evaluation CLIs."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(slots=True)
class EvalRunConfig:
    """Shared configuration for running external-model evaluations."""

    pred_dir: str
    mgf_dir: str
    output: str
    hdf_dir: str | None = None
    export_tokenized_only: bool = False
    export_tokenized_with_metrics: bool = False
    output_tokenized: str | None = None
    log_level: str = "INFO"
    accept_malformed_pyroglu: bool = False


def normalize_log_level(level: str) -> str:
    """Normalize and validate a log level string."""
    normalized = level.upper()
    if normalized not in LOG_LEVELS:
        raise ValueError(f"Invalid log level '{level}'. Choose one of: {', '.join(LOG_LEVELS)}")
    return normalized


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
