"""Shared helpers for the external model evaluation CLIs."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
RAW_ACCURACY_METRIC_NAME = "test/mass_precision_recall_batched"
FDR_METRIC_NAME = "test/mass_recall_at_fdr"
PUBLISHED_METRIC_NAMES = (RAW_ACCURACY_METRIC_NAME, FDR_METRIC_NAME)


def published_metric_names(
    *,
    model_name: str | None = None,
    score_sub: str | None = None,
) -> tuple[str, ...]:
    """Return shared metrics approved for publication by one model.

    Parameters
    ----------
    model_name : str, optional
        Registered model name when policy is applied after scoring.
    score_sub : str, optional
        External-evaluator subcommand when policy is applied during scoring.

    Returns
    -------
    tuple[str, ...]
        Metric group names that may enter shared benchmark results.

    Notes
    -----
    RNoVA retains its native target-decoy filtering during internal discovery,
    but the benchmark does not publish a final peptide-FDR metric for it. Its
    native Q-score sum remains available for diagnostics and PR curves.
    """
    if model_name == "RNoVA" or score_sub == "rnova":
        return (RAW_ACCURACY_METRIC_NAME,)
    return PUBLISHED_METRIC_NAMES


def publishes_fdr(*, model_name: str | None = None, score_sub: str | None = None) -> bool:
    """Return whether one model publishes the shared final peptide-FDR metric.

    Parameters
    ----------
    model_name : str, optional
        Registered model name.
    score_sub : str, optional
        External-evaluator subcommand.

    Returns
    -------
    bool
        Whether shared FDR point estimates and bootstrap replicates are allowed.
    """
    return FDR_METRIC_NAME in published_metric_names(model_name=model_name, score_sub=score_sub)


@dataclass(slots=True)
class EvalRunConfig:
    """Shared configuration for running external-model evaluations."""

    pred_dir: str
    mgf_dir: str
    output: str
    hdf_dir: str | None = None
    reference_repair: Path | None = None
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
