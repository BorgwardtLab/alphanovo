"""Peptide recall of every ablation row with paired backbone-bootstrap intervals.

Recall is the fraction of all spectra whose top candidate matches the reference
peptide by residue mass with a score of at least zero, as in ``validation.json``.
Rows of one dataset share bootstrap draws over I/L-normalized reference
backbones, so their intervals describe evaluation-sample uncertainty for fixed
checkpoints.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.tokenizers import DecodeDirection
from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap
from experiments.ablations.inference.validation import dataset_inputs
from experiments.ablations.isolation_window.analysis import score_rows
from experiments.ablations.labels import GROUPS, Row
from experiments.ablations.prediction_inputs import (
    align_prediction_rows,
    load_checkpoint_alphabet,
    prediction_rows,
    source_references,
)


@cache
def _references(peak_path: str, checkpoint: str) -> tuple[list[int], list[str], dict]:
    alphabet = load_checkpoint_alphabet(checkpoint)
    backbones, references = source_references(
        dataset_inputs({"name": Path(peak_path).name, "path": peak_path}), alphabet
    )
    order = sorted(references)
    return order, [backbones[identifier] for identifier in order], references


def row_correctness(destination: Path, decoder: DecodeDirection | None) -> tuple[list[int], list[str], np.ndarray]:
    """Score one evaluation's top candidates against its source references.

    Parameters
    ----------
    destination : pathlib.Path
        Evaluation directory containing the saved ``config.yaml``.
    decoder : {"n_to_c", "c_to_n"} or None
        Rank this decoder's candidates alone; ``None`` uses the fused ranking.

    Returns
    -------
    tuple
        Sorted spectrum IDs, their reference backbones and per-spectrum success.
    """
    config = OmegaConf.load(destination / "config.yaml")
    checkpoint = config.inference.model.checkpoint
    order, backbones, references = _references(config.inference.peak_path, checkpoint)
    rows, _ = prediction_rows(Path(config.inference.output_path), decoder=decoder)
    rows = align_prediction_rows(rows, order, str(destination))
    scores, _emitted, correct = score_rows(rows, load_checkpoint_alphabet(checkpoint), references)
    return order, backbones, correct & (scores >= 0)


def recall_intervals(study_root: Path, settings: BootstrapSettings) -> pd.DataFrame:
    """Estimate recall for every row with validated predictions on each dataset.

    Parameters
    ----------
    study_root : pathlib.Path
        Study directory holding ``inference/<variant>/<profile>/<dataset>``.
    settings : BootstrapSettings
        Replicates, seed and confidence level shared by every dataset.

    Returns
    -------
    pandas.DataFrame
        One record per dataset and row, recall and interval as fractions.
    """
    inference = study_root / "inference"
    datasets = sorted(path.name for path in (inference / "baseline" / "holdouts").iterdir())
    records = []
    for dataset in datasets:
        rows: dict[str, tuple[str, Row]] = {}
        for group, group_rows in GROUPS.items():
            for key, row in group_rows.items():
                if (inference / row.variant / row.profile / dataset / "validation.json").exists():
                    rows[key] = (group, row)
                else:
                    logger.warning("No validated predictions for {} on {}; row omitted.", key, dataset)
        columns, reference = [], None
        for _group, row in rows.values():
            order, backbones, correct = row_correctness(inference / row.variant / row.profile / dataset, row.decoder)
            if reference is not None and (order, backbones) != reference:
                raise ValueError(f"{row.variant}/{row.profile} evaluated different spectra on {dataset}.")
            reference = (order, backbones)
            columns.append(correct)
        result = cluster_bootstrap(np.column_stack(columns), np.asarray(reference[1]), settings=settings)
        for column, (key, (group, row)) in enumerate(rows.items()):
            records.append(
                {
                    "dataset": dataset,
                    "group": group,
                    "row": key,
                    "label": row.label,
                    "recall": result.estimates[column],
                    "lower": result.lower[column],
                    "upper": result.upper[column],
                    "interval_status": result.statuses[column],
                    "n_spectra": len(reference[0]),
                    "n_backbones": result.n_units,
                }
            )
        logger.info("Estimated recall for {} rows on {}.", len(rows), dataset)
    return pd.DataFrame.from_records(records)
