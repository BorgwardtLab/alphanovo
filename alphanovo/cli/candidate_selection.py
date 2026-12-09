"""Select de novo predictions by their calibrated scores, pooled or by group, and optionally extend a FASTA.

The calibrated score is the confidence head's probability that a prediction is right, so 1 - score is its
predicted error. The cutoff of a population accepts its predictions from the highest calibrated score down while
their mean predicted error stays at or below ``predicted_error``. Selection reads only the predictions, so it needs
no database search of the same spectra.
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.extend_fasta import extend_fasta
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    canonicalize_predictions,
)
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.reference_matching import FilterOptions

PREDICTION_COLUMNS = [
    "spec_idx",
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    "beam_rank",
    "prec_mz",
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_BAGS,
]


class Filtering(StrEnum):
    """Threshold applied to each prediction: the pooled one or that of its group."""

    POOLED = "pooled"
    GROUP = "group"


def _read_predictions(acquisitions: DictConfig) -> pd.DataFrame:
    """Read each acquisition's CSV and keep its top prediction per scan, which must have a calibrated score."""
    frames = []
    for raw_name, path in acquisitions.items():
        predictions = canonicalize_predictions(pd.read_csv(path, usecols=PREDICTION_COLUMNS, engine="pyarrow"))
        missing = predictions[PREDICTION_COLUMN_CALIBRATED_SCORE].isna()
        if missing.any():
            raise ValueError(
                f"{int(missing.sum())} top predictions in {path} have no {PREDICTION_COLUMN_CALIBRATED_SCORE}"
            )
        frames.append(predictions.assign(raw_name=raw_name))
    return pd.concat(frames, ignore_index=True)


def _calibrated_score_cutoff(scores: np.ndarray, predicted_error: float) -> float:
    """Lowest calibrated score of the predictions accepted from the highest score down while their mean
    predicted error, 1 - score, stays at or below ``predicted_error``; infinite when none qualifies."""
    ordered = np.sort(scores)[::-1]
    mean_error = np.cumsum(1.0 - ordered) / np.arange(1, len(ordered) + 1)
    within = np.flatnonzero(mean_error <= predicted_error)
    return float(ordered[within[-1]]) if len(within) else float("inf")


def _select_thresholds(predictions: pd.DataFrame, groups: DictConfig, predicted_error: float) -> pd.DataFrame:
    """Calculate the pooled cutoff and that of each group, with the predictions each accepts."""
    scores = predictions[PREDICTION_COLUMN_CALIBRATED_SCORE].to_numpy()
    group_indices = predictions.groupby("group", sort=False).indices
    rows = []
    for group in ["pooled", *groups]:
        group_scores = scores if group == "pooled" else scores[group_indices[group]]
        threshold = _calibrated_score_cutoff(group_scores, predicted_error)
        rows.append(
            {
                "group": group,
                "threshold": threshold,
                "total": len(group_scores),
                "accepted": int((group_scores >= threshold).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def _residue_predictions(accepted: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split accepted predictions into residue sequences and decoder outputs a FASTA cannot hold."""
    sequences = accepted[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence, na_action="ignore")
    valid = sequences.fillna("").map(lambda sequence: bool(sequence) and set(sequence) <= set(STANDARD_AMINO_ACIDS))
    reasons = pd.Series("non_residue_sequence", index=accepted.index)
    reasons.loc[sequences.isna()] = "missing_sequence"
    reasons.loc[sequences.eq("")] = "empty_sequence"
    return accepted.loc[valid], accepted.loc[~valid].assign(exclusion_reason=reasons.loc[~valid])


def _validate_config(config: DictConfig) -> None:
    """Reject groups that do not partition the acquisitions and group filtering without groups."""
    members = [name for acquisitions in config.groups.values() for name in acquisitions]
    if config.groups and (len(members) != len(set(members)) or set(members) != set(config.acquisitions)):
        raise ValueError("Groups must partition the configured acquisitions exactly once")
    if "pooled" in config.groups:
        raise ValueError("Group name 'pooled' is reserved for the combined calculation")
    if Filtering(config.filtering) is Filtering.GROUP and not config.groups:
        raise ValueError("Group filtering requires configured groups")


def run(config: DictConfig | dict) -> None:
    """Select predictions by their calibrated score cutoffs and optionally extend a FASTA.

    Parameters
    ----------
    config : omegaconf.DictConfig or dict
        Acquisitions, groups, ``predicted_error``, ``filtering``, output directory and optional
        ``extend_fasta`` settings.
    """
    defaults = {"predicted_error": 0.05, "filtering": Filtering.POOLED.value, "groups": {}}
    configuration = OmegaConf.merge(defaults, config)
    _validate_config(configuration)
    output = Path(configuration.paths.output_dir)
    configure_logging(output / "candidate_selection.log")
    predictions = _read_predictions(configuration.acquisitions)
    group_names = {name: group for group, acquisitions in configuration.groups.items() for name in acquisitions}
    predictions["group"] = predictions.raw_name.map(group_names)
    summary = _select_thresholds(predictions, configuration.groups, configuration.predicted_error)
    thresholds = (
        predictions.group.map(summary.threshold)
        if Filtering(configuration.filtering) is Filtering.GROUP
        else summary.threshold["pooled"]
    )
    accepted, excluded = _residue_predictions(
        predictions[predictions[PREDICTION_COLUMN_CALIBRATED_SCORE] >= thresholds]
    )
    accepted.to_csv(output / "accepted_predictions.csv", index=False)
    excluded.to_csv(output / "invalid_prediction_exclusions.csv", index=False)
    summary.to_csv(output / "thresholds.csv")
    OmegaConf.save(configuration, output / "candidate_selection.yaml", resolve=True)
    logger.info(
        "{}\nAccepted {} predictions using {} thresholds and set aside {} without a residue sequence",
        summary.to_string(),
        len(accepted),
        configuration.filtering,
        len(excluded),
    )
    if "extend_fasta" in configuration:
        extension = configuration.extend_fasta
        result = extend_fasta(
            [str(output / "accepted_predictions.csv")],
            [Path(path) for path in extension.reference_fastas],
            output / "extended.fasta",
            FilterOptions(**extension.options),
            workers=extension.workers,
        )
        logger.info("Appended {} peptides to {}", result.stats.appended, output / "extended.fasta")


def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Run candidate selection on the settings of a YAML file; see :func:`run`."""
    run(OmegaConf.load(config))


if __name__ == "__main__":
    typer.run(main)
