"""Evaluate RNoVA sequences using summed native, unnormalized token Q-scores."""

import csv
import math
from decimal import Decimal, InvalidOperation

import torch

from alphanovo.utils.logging import configure_logging
from external_model_evals._common import EvalRunConfig, normalize_log_level, published_metric_names
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    export_prediction_folder,
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)

CONFIDENCE_POLICY = "native_token_q_score_sum"


def _native_score(raw: str, residue_count: int | None, *, reference_aligned: bool = False) -> float:
    if residue_count == 0 and (not raw.strip() or (reference_aligned and raw == "nan")):
        return math.nan
    try:
        scores = [Decimal(value.strip()) for value in raw.split(";")]
    except InvalidOperation as error:
        raise ValueError(f"Invalid RNoVA native score: {raw!r}") from error
    if residue_count is not None and len(scores) != residue_count:
        raise ValueError(f"RNoVA score count {len(scores)} does not match residue count {residue_count}")
    if any(value.is_nan() or value == Decimal("Infinity") for value in scores):
        raise ValueError(f"Invalid RNoVA native score: {raw!r}")
    if Decimal("-Infinity") in scores:
        return -math.inf
    # Sum serialized decimals before converting to float so equal native sums remain tied.
    result = float(sum(scores, Decimal(0)))
    if not math.isfinite(result):
        raise ValueError(f"RNoVA native score sum overflows: {raw!r}")
    return result


def load_rnova_predictions(pred_path: str) -> LoadedPredictions | None:
    """Read a native SeqFiller export without transforming its Q-scores.

    Parameters
    ----------
    pred_path : str
        CSV containing native ``title``, ``sequence`` and ``score`` columns.

    Returns
    -------
    LoadedPredictions | None
        Sequences and summed native Q-scores in physical CSV order, or None for
        a header-only export. Native titles are SCANS labels, which may repeat
        and are not positional indices. Canonical scattered exports declare
        full reference row order with ``benchmark_alignment=full_reference``.

    Notes
    -----
    The native decoder uses the token-score sum to choose between decoding
    directions. This uncalibrated ranking is neither a probability nor the
    native target-decoy filtering procedure. Negative infinity is a valid
    bottom rank; NaN represents an absent prediction. Malformed sequences stay
    ranked errors, but their unknown residue count cannot be checked.
    """
    with open(pred_path, newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"title", "sequence", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"RNoVA export requires columns {sorted(required)}: {pred_path}")
        reference_aligned = "benchmark_alignment" in reader.fieldnames
        rows = list(reader)
    if not rows:
        return None
    if any(row["sequence"] is None or row["score"] is None for row in rows):
        raise ValueError(f"Incomplete RNoVA sequence or native score row: {pred_path}")
    if reference_aligned and any(row["benchmark_alignment"] != "full_reference" for row in rows):
        raise ValueError(f"RNoVA benchmark_alignment must uniformly equal full_reference: {pred_path}")
    sequences, mods, mod_sites, failed = extract_aa_sequence_and_mod_details(
        [row["sequence"] for row in rows], prediction=True
    )
    scores = [
        _native_score(row["score"], None if parse_failed else len(sequence), reference_aligned=reference_aligned)
        for row, sequence, parse_failed in zip(rows, sequences, failed, strict=True)
    ]
    return LoadedPredictions(
        sequences=sequences,
        mods=mods,
        mod_sites=mod_sites,
        confidence=torch.tensor(scores, dtype=torch.float64),
        index_addressed=False,
        reference_aligned=reference_aligned,
    )


def run(config: EvalRunConfig) -> None:
    """Evaluate native RNoVA exports with the shared headline benchmark metrics.

    Parameters
    ----------
    config : EvalRunConfig
        Prediction, reference and output paths and export options.
    """
    configure_logging(level=normalize_log_level(config.log_level))
    if not config.export_tokenized_only:
        process_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output,
            ".csv",
            load_rnova_predictions,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
            metric_names=published_metric_names(score_sub="rnova"),
        )
    if config.export_tokenized_only or config.export_tokenized_with_metrics:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".csv",
            load_rnova_predictions,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
