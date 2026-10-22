"""PTM-aware same-spectrum HLA scoring from standardized prediction tables."""

import math

import numpy as np
import pandas as pd

from alphanovo.utils.metrics import mass_aa_match_count
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared import input_evidence as ie
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

_KEYS = ["rawbase", "scan"]
METRIC_ENDPOINT = "ptm_aware_novor"


def _reference_frame(gt: str, cohort_path: str) -> pd.DataFrame:
    labels = ie.cohort_labels(gt, cohort_path)
    if len(ie.spectrum_keys(labels)) != len(labels):
        raise ValueError("reference labels repeat a spectrum")
    if "target_masses" not in labels:
        raise ValueError("reference table requires standardized target_masses")
    masses = [np.asarray(values, dtype=float) for values in labels.target_masses]
    if any(values.ndim != 1 or not len(values) or not np.isfinite(values).all() for values in masses):
        raise ValueError("reference masses must be nonempty, one-dimensional and finite")
    labels["_masses_gt"] = [values.tolist() for values in masses]
    labels["nAA"] = labels.sequence.str.len()
    labels["pep_gt"] = labels.sequence.str.replace("I", "L", regex=False)
    if "score" in labels:
        labels = labels.rename(columns={"score": "reference_score"})
    return labels


def _prediction_frame(path: str, runs: set[str], reference_keys: pd.MultiIndex) -> pd.DataFrame:
    predictions = ds.load_top_beam(path)
    if set(predictions.rawbase) - runs:
        raise ValueError("normalized predictions contain runs outside the declared cohort")
    predictions = predictions.loc[pd.MultiIndex.from_frame(predictions[_KEYS]).isin(reference_keys)].copy()
    masses = [np.asarray(values, dtype=float) for values in predictions.pred_masses]
    if any(values.ndim != 1 or np.isinf(values).any() for values in masses):
        raise ValueError("prediction mass arrays must be one-dimensional and cannot contain infinity")
    if any(bool(len(values)) != emitted for values, emitted in zip(masses, predictions.emitted, strict=True)):
        raise ValueError("prediction masses disagree with emission flags")
    predictions["_masses_pred"] = [values.tolist() for values in masses]
    return predictions[[*_KEYS, "_masses_pred", "emitted", "valid", "pep_pred", "score"]]


def score_predictions(predictions_path: str, gt: str, cohort_path: str) -> pd.DataFrame:
    """Score every reference spectrum, retaining absent predictions as recall misses."""
    labels = _reference_frame(gt, cohort_path)
    predictions = _prediction_frame(
        predictions_path, set(ie.load_cohort(cohort_path)["runs"]), pd.MultiIndex.from_frame(labels[_KEYS])
    )
    return _score_frame(labels, predictions)


def load_scored_frames(benchmark_key: str, gt: str, models: list[str]) -> dict[str, pd.DataFrame]:
    """Score configured models against a shared labelled reference population."""
    benchmark = BENCHMARKS[benchmark_key]
    labels = _reference_frame(gt, benchmark.cohort_path)
    runs = set(ie.load_cohort(benchmark.cohort_path)["runs"])
    reference_keys = pd.MultiIndex.from_frame(labels[_KEYS])
    return {
        model: _score_frame(labels, _prediction_frame(benchmark.pred_dirs[model], runs, reference_keys))
        for model in models
    }


def _score_frame(labels: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    frame = labels.merge(predictions, on=_KEYS, how="left", validate="one_to_one")
    frame["emitted"] = frame["emitted"].eq(other=True)
    frame["valid"] = frame["valid"].eq(other=True)
    frame["pep_pred"] = frame["pep_pred"].fillna("")
    frame["mass_valid"] = pd.Series(
        [
            bool(emitted and prediction and all(math.isfinite(mass) for mass in prediction))
            for prediction, emitted in frame[["_masses_pred", "emitted"]].itertuples(index=False, name=None)
        ],
        index=frame.index,
        dtype=bool,
    )
    target_counts, prediction_counts, matches, peptide_matches = [], [], [], []
    for target, prediction, emitted in frame[["_masses_gt", "_masses_pred", "emitted"]].itertuples(
        index=False, name=None
    ):
        n_target = len(target)
        n_prediction = len(prediction) if emitted else 0
        n_match = mass_aa_match_count(target, prediction) if emitted else 0
        target_counts.append(n_target)
        prediction_counts.append(n_prediction)
        matches.append(n_match)
        peptide_matches.append(bool(emitted and n_target == n_prediction == n_match))
    frame["n_targ_aa"], frame["n_pred_aa"], frame["n_match_aa"] = target_counts, prediction_counts, matches
    frame["novor_match"] = pd.Series(peptide_matches, index=frame.index, dtype=bool)
    return frame.drop(columns=["_masses_gt", "_masses_pred"])


def summarize(frame: pd.DataFrame) -> dict:
    """Aggregate peptide counts and micro-averaged Novor amino-acid counts.

    Parameters
    ----------
    frame : pandas.DataFrame
        Full cohort or a reference-defined subset returned by ``score_predictions``.

    Returns
    -------
    dict
        Counts, peptide/AA recall and precision, and the PTM-aware endpoint marker.
        A nonempty reference with no emissions has precision one; empty references
        have undefined rates. Invalid mass emissions remain precision errors;
        unresolved descriptive backbones are counted separately.
    """
    labeled = len(frame)
    emitted = int(frame["emitted"].sum())
    matched = int(frame["novor_match"].sum())
    n_target = int(frame["n_targ_aa"].sum())
    n_prediction = int(frame["n_pred_aa"].sum())
    n_match = int(frame["n_match_aa"].sum())
    unranked = int((frame["emitted"] & frame["score"].isna()).sum())
    return {
        "n_labeled": labeled,
        "n_predicted": emitted,
        "n_matched": matched,
        "n_invalid_emitted": int((frame["emitted"] & ~frame["mass_valid"]).sum()),
        "n_unresolved_backbone_emitted": int((frame["emitted"] & ~frame["valid"]).sum()),
        "n_abstained": labeled - emitted,
        "n_unranked_emitted": unranked,
        "n_targ_aa": n_target,
        "n_pred_aa": n_prediction,
        "n_match_aa": n_match,
        "coverage": emitted / labeled if labeled else math.nan,
        "peptide_recall": matched / labeled if labeled else math.nan,
        "peptide_precision": (matched / emitted if emitted else 1.0) if labeled else math.nan,
        "aa_recall": n_match / n_target if n_target else math.nan,
        "aa_precision": (n_match / n_prediction if n_prediction else 1.0) if labeled else math.nan,
        "confidence_curve_status": "missing_confidence" if unranked else ("ok" if emitted else "no_emissions"),
        "metric_endpoint": METRIC_ENDPOINT,
    }


def per_length(frame: pd.DataFrame, lengths: list[int]) -> pd.DataFrame:
    """Summarize accuracy for each requested reference peptide length.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored reference PSMs.
    lengths : list[int]
        Requested reference lengths, in plotting order.

    Returns
    -------
    pandas.DataFrame
        ``nAA``, ``n_labeled``, ``n_predicted``, ``recall``, ``precision`` and
        ``metric_endpoint``. Rates follow ``summarize``, including empty bins.
    """
    rows = []
    for length in lengths:
        summary = summarize(frame.loc[frame["nAA"].eq(length)])
        rows.append(
            {
                "nAA": length,
                "n_labeled": summary["n_labeled"],
                "n_predicted": summary["n_predicted"],
                "recall": summary["peptide_recall"],
                "precision": summary["peptide_precision"],
                "metric_endpoint": METRIC_ENDPOINT,
            }
        )
    return pd.DataFrame(rows, columns=["nAA", "n_labeled", "n_predicted", "recall", "precision", "metric_endpoint"])
