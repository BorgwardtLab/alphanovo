"""PTM-aware same-spectrum HLA scoring from standardized prediction tables."""

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.peptides import reference_residue_masses
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.evaluation import ENTRY_KEYS, align_predictions
from experiments.benchmark.scoring import score_predictions as score_mass_predictions
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared import input_evidence as ie
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

_KEYS = ENTRY_KEYS
METRIC_ENDPOINT = "ptm_aware_novor"


def _reference_frame(gt: str, cohort_path: str) -> pd.DataFrame:
    labels = ie.cohort_labels(gt, cohort_path)
    masses = [
        reference_residue_masses(row.sequence, row.mods, row.mod_sites).tolist()
        for row in labels.itertuples(index=False)
    ]
    labels["target_masses"] = masses
    labels["nAA"] = labels.sequence.str.len()
    labels["pep_gt"] = labels.sequence.str.replace("I", "L", regex=False)
    if "score" in labels:
        labels = labels.rename(columns={"score": "reference_score"})
    return labels


def score_predictions(predictions_path: str, gt: str, cohort_path: str, *, model: str) -> pd.DataFrame:
    """Score every reference PSM after validating the complete prediction population.

    Parameters
    ----------
    predictions_path, gt, cohort_path : str
        Standardized predictions, selected references and full cohort declaration.
    model : str
        Canonical model identity saved with the shared match counts.

    Returns
    -------
    pandas.DataFrame
        Shared mass-match counts with HLA sample, allele and backbone annotations.
    """
    labels = ie.cohort_labels(gt, cohort_path)
    full = _reference_frame(ie.load_cohort(cohort_path)["reference"]["path"], cohort_path)
    aligned = align_predictions(ds.load_top_beam(predictions_path), full, prediction_columns=("valid", "pep_pred"))
    positions = ie.entry_keys(full).get_indexer(ie.entry_keys(labels))
    assert (positions >= 0).all(), "selected labels must belong to the full cohort"
    aligned["valid"] = aligned["valid"].eq(other=True)
    aligned["pep_pred"] = aligned["pep_pred"].fillna("")
    aligned["mass_valid"] = aligned["pred_masses"].map(lambda masses: bool(masses) and np.isfinite(masses).all())
    return score_mass_predictions(aligned, model).iloc[positions].reset_index(drop=True)


def save_scores(benchmark_key: str) -> None:
    """Save full and held-out HLA match counts before rendering.

    Parameters
    ----------
    benchmark_key : str
        Benchmark in the explicitly selected HLA campaign configuration.
    """
    benchmark = BENCHMARKS[benchmark_key]
    labels = ie.cohort_labels(benchmark.gt_deleaked, benchmark.cohort_path)
    output = Path(benchmark.eval_dir)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.with_suffix(".log"))
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        directories = (staging, staging / "deleaked")
        summaries = [[], []]
        for model, path in benchmark.pred_dirs.items():
            frame = score_predictions(path, benchmark.gt, benchmark.cohort_path, model=model)
            positions = ie.entry_keys(frame).get_indexer(ie.entry_keys(labels))
            assert (positions >= 0).all()
            for index, selected in enumerate((frame, frame.iloc[positions].reset_index(drop=True))):
                directory = directories[index]
                (directory / "psm").mkdir(parents=True, exist_ok=True)
                selected.to_parquet(directory / "psm" / f"{model}.parquet", index=False)
                summaries[index].append({"model": model, **summarize(selected)})
        for directory, records in zip(directories, summaries, strict=True):
            pd.DataFrame(records).to_csv(directory / "metrics.csv", index=False)
        staging.rename(output)
    logger.info("Saved HLA accuracy for {} models in {}", len(benchmark.pred_dirs), output)


def load_scored_frames(benchmark_key: str, gt: str, models: list[str]) -> dict[str, pd.DataFrame]:
    """Read saved counts for the configured full or held-out HLA population.

    Parameters
    ----------
    benchmark_key : str
        Benchmark in the HLA campaign configuration.
    gt : str
        Configured full or held-out reference table.
    models : list of str
        Canonical model identities to load.

    Returns
    -------
    dict of pandas.DataFrame
        Saved counts in reference order. Rendering never decodes or scores predictions.
    """
    benchmark = BENCHMARKS[benchmark_key]
    if gt == benchmark.gt:
        directory = Path(benchmark.eval_dir)
    elif gt == benchmark.gt_deleaked:
        directory = Path(benchmark.eval_dir_deleaked)
    else:
        raise ValueError("select the configured full or held-out HLA reference table")
    labels = ie.cohort_labels(gt, benchmark.cohort_path)
    frames = {}
    columns = [*_KEYS, "source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"]
    for model in models:
        frame = pd.read_parquet(directory / "psm" / f"{model}.parquet")
        if not frame[columns].equals(labels[columns].reset_index(drop=True)):
            raise ValueError("saved HLA counts do not match the configured reference population")
        frames[model] = frame
    return frames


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
    matched = int(frame["is_correct"].sum())
    n_target = int(frame["aa_target"].sum())
    n_prediction = int(frame["aa_predicted"].sum())
    n_match = int(frame["aa_matches"].sum())
    unranked = int((frame["emitted"] & frame["score"].isna()).sum())
    return {
        "n_labeled": labeled,
        "n_psms": labeled,
        "n_spectra": len(frame.drop_duplicates(["dataset", "source_file", "source_spectrum_id"])),
        "n_predicted": emitted,
        "n_matched": matched,
        "n_invalid_emitted": int((frame["emitted"] & ~frame["mass_valid"]).sum()),
        "n_unresolved_backbone_emitted": int((frame["emitted"] & ~frame["valid"]).sum()),
        "n_abstained": labeled - emitted,
        "n_unranked_emitted": unranked,
        "aa_target": n_target,
        "aa_predicted": n_prediction,
        "aa_matches": n_match,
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


if __name__ == "__main__":
    typer.run(save_scores)
