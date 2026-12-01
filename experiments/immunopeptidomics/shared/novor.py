"""PTM-aware same-spectrum HLA scoring from standardized prediction tables."""

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.peptides import reference_residue_masses
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_metrics import precision_recall_from_counts
from experiments.benchmark.evaluation import ENTRY_KEYS, align_predictions
from experiments.benchmark.scoring import score_predictions as score_mass_predictions
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared import input_evidence as ie
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant


def _reference_labels(gt: str, cohort_path: str) -> pd.DataFrame:
    labels = ie.cohort_labels(gt, cohort_path).drop(columns="peptide_unmod", errors="ignore")
    return labels.assign(
        nAA=labels.sequence.str.len(),
        pep_gt=labels.sequence.str.replace("I", "L", regex=False),
    )


def reference_frame(gt: str, cohort_path: str) -> pd.DataFrame:
    """Load HLA reference PSMs with their PTM-aware target masses.

    Parameters
    ----------
    gt : str
        Prepared reference Parquet.
    cohort_path : str
        Cohort JSON declaring the full reference and its acquisition runs.

    Returns
    -------
    pandas.DataFrame
        PSMs in reference order with their lengths, I/L-normalized backbones and residue masses.
    """
    labels = _reference_labels(gt, cohort_path)
    labels["target_masses"] = [
        reference_residue_masses(row.sequence, row.mods, row.mod_sites).tolist()
        for row in labels.itertuples(index=False)
    ]
    return labels


def score_predictions(predictions_path: str, references: pd.DataFrame, *, model: str) -> pd.DataFrame:
    """Score every reference PSM after validating the complete prediction population.

    Parameters
    ----------
    predictions_path : str
        Standardized predictions for the full cohort.
    references : pd.DataFrame
        Full prepared reference with target masses and HLA annotations.
    model : str
        Canonical model identity saved with the shared match counts.

    Returns
    -------
    pandas.DataFrame
        Shared mass-match counts with HLA sample, allele and backbone annotations.
    """
    aligned = align_predictions(
        ds.load_top_beam(predictions_path), references, prediction_columns=("valid", "pep_pred")
    )
    aligned["valid"] = aligned["valid"].eq(other=True)
    aligned["pep_pred"] = aligned["pep_pred"].fillna("")
    aligned["mass_valid"] = aligned["pred_masses"].map(lambda masses: bool(masses) and np.isfinite(masses).all())
    return score_mass_predictions(aligned, model)


def save_scores(benchmark_key: str) -> None:
    """Save full and held-out HLA match counts before rendering.

    Parameters
    ----------
    benchmark_key : str
        Benchmark in the explicitly selected HLA campaign configuration.
    """
    benchmark = BENCHMARKS[benchmark_key]
    output = Path(benchmark.eval_dir)
    if output.exists():
        raise FileExistsError(output)
    full = reference_frame(benchmark.gt, benchmark.cohort_path)
    heldout = ie.cohort_labels(benchmark.gt_deleaked, benchmark.cohort_path)
    positions = pd.Series(range(len(full)), index=ie.entry_keys(full))
    heldout_positions = positions.loc[ie.entry_keys(heldout)].to_numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.with_suffix(".log"))
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        summaries: dict[Path, list[dict]] = {staging: [], staging / "deleaked": []}
        for directory in summaries:
            (directory / "psm").mkdir(parents=True)
        for model, path in benchmark.pred_dirs.items():
            frame = score_predictions(path, full, model=model)
            heldout_frame = frame.iloc[heldout_positions].reset_index(drop=True)
            for directory, selected in ((staging, frame), (staging / "deleaked", heldout_frame)):
                selected.to_parquet(directory / "psm" / f"{model}.parquet", index=False)
                summaries[directory].append({"model": model, **summarize(selected)})
        for directory, records in summaries.items():
            pd.DataFrame(records).to_csv(directory / "metrics.csv", index=False)
        staging.rename(output)
    logger.info("Saved HLA accuracy for {} models in {}", len(benchmark.pred_dirs), output)


def load_scored_frames(benchmark_key: str, models: list[str], *, deleaked: bool) -> dict[str, pd.DataFrame]:
    """Read saved counts for the configured full or held-out HLA population.

    Parameters
    ----------
    benchmark_key : str
        Benchmark in the HLA campaign configuration.
    models : list of str
        Canonical model identities to load.
    deleaked : bool
        Select held-out PSMs when true or the full reference when false.

    Returns
    -------
    dict of pandas.DataFrame
        Saved counts in reference order. Rendering never decodes or scores predictions.
    """
    gt, eval_dir, _ = variant(benchmark_key, deleaked=deleaked)
    labels = _reference_labels(gt, BENCHMARKS[benchmark_key].cohort_path)
    columns = [*ENTRY_KEYS, "source_file", "source_spectrum_id", "sequence", "mods", "mod_sites", "nAA", "pep_gt"]
    reference = labels[columns].reset_index(drop=True)
    frames = {}
    for model in models:
        frame = pd.read_parquet(Path(eval_dir) / "psm" / f"{model}.parquet")
        if not frame[columns].equals(reference):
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
        Counts and PTM-aware peptide and amino-acid recall and precision.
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
    rates = precision_recall_from_counts(
        aa_target=n_target,
        aa_predicted=n_prediction,
        aa_matched=n_match,
        pep_target=labeled,
        pep_emitted=emitted,
        pep_matched=matched,
    )
    return {
        "n_labeled": labeled,
        "n_spectra": len(frame.drop_duplicates(["dataset", "source_file", "source_spectrum_id"])),
        "n_predicted": emitted,
        "n_matched": matched,
        "n_invalid_emitted": int((frame["emitted"] & ~frame["mass_valid"]).sum()),
        "n_unresolved_backbone_emitted": int((frame["emitted"] & ~frame["valid"]).sum()),
        "n_abstained": labeled - emitted,
        "n_unranked_emitted": int((frame["emitted"] & frame["score"].isna()).sum()),
        "aa_target": n_target,
        "aa_predicted": n_prediction,
        "aa_matches": n_match,
        "coverage": emitted / labeled if labeled else math.nan,
        "peptide_recall": rates["pep_recall"],
        "peptide_precision": rates["pep_precision"],
        "aa_recall": rates["aa_recall"],
        "aa_precision": rates["aa_prec"],
    }


def _peptide_set(values: pd.Series) -> set[str]:
    peptides = set(values.dropna().astype(str))
    peptides.discard("")
    return peptides


def recovery_counts(spectra_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count reference backbones recovered by PTM-aware matches on their labelled spectra.

    Parameters
    ----------
    spectra_by_model : dict[str, pd.DataFrame]
        Scored PSMs from the shared reference population, keyed by model.

    Returns
    -------
    pd.DataFrame
        Unique reference and recovered backbone counts and recovery rates per model.
    """
    if not spectra_by_model:
        raise ValueError("at least one model spectrum table is required")
    rows = []
    for model, frame in spectra_by_model.items():
        missing = {"pep_gt", "is_correct"} - set(frame.columns)
        if missing:
            raise ValueError(f"spectrum table lacks required columns: {sorted(missing)}")
        search_peptides = _peptide_set(frame["pep_gt"])
        correctly_assigned = _peptide_set(frame.loc[frame["is_correct"], "pep_gt"])
        rows.append(
            {
                "model": model,
                "gt_peptides": len(search_peptides),
                "correctly_assigned_unique_peptides": len(correctly_assigned),
                "reference_backbone_recall": len(correctly_assigned) / len(search_peptides)
                if search_peptides
                else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("model").sort_values("correctly_assigned_unique_peptides")


@dataclass(frozen=True)
class LengthBins:
    """Right-closed peptide length intervals and their displayed labels."""

    edges: tuple[float, ...]
    labels: pd.Index
    include_empty: bool
    count_label_rotation: float = 0
    inside_label_bins: tuple[str, ...] = ()
    tick_rotation: float = 0


def summarize_lengths(
    scored_frames: dict[str, pd.DataFrame], bins: LengthBins
) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Summarize HLA accuracy by reference peptide length and recovery across the selected bins.

    Parameters
    ----------
    scored_frames : dict[str, pd.DataFrame]
        Saved model scores in the common reference order validated by ``load_scored_frames``.
    bins : LengthBins
        Length intervals, plotting order and whether empty bins appear in the metrics.

    Returns
    -------
    counts : pd.Series
        Reference PSM count in each displayed bin.
    recovery : pd.DataFrame
        Unique reference backbone recovery per model across these PSMs.
    metrics : dict[str, pd.DataFrame]
        Per-model summaries with the Figure 2 peptide rate columns ``novor_recall`` and ``novor_precision``.
    """
    if not scored_frames:
        raise ValueError("length summaries require at least one model spectrum table")
    lengths = next(iter(scored_frames.values()))["nAA"]
    groups = pd.cut(lengths, bins.edges, labels=bins.labels)
    positions = groups.groupby(groups, observed=False).indices
    counts = pd.Series([len(positions[label]) for label in bins.labels], index=bins.labels, name="n_labeled")
    if not bins.include_empty:
        counts = counts.loc[counts.gt(0)]

    included = groups.notna().to_numpy()
    recovery_frames = {}
    metrics = {}
    for model, frame in scored_frames.items():
        recovery_frames[model] = frame.loc[included, ["pep_gt", "is_correct"]]
        summaries = [summarize(frame.iloc[positions[label]]) for label in bins.labels]
        table = pd.DataFrame(summaries, index=bins.labels).loc[counts.index]
        metrics[model] = table.rename(
            columns={"peptide_recall": "novor_recall", "peptide_precision": "novor_precision"}
        ).reset_index()
    return counts, recovery_counts(recovery_frames), metrics


def load_length_summary(
    benchmark_key: str, models: list[str], bins: LengthBins, *, deleaked: bool
) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load reference PSM counts, backbone recovery and length metrics for one HLA cohort.

    Parameters
    ----------
    benchmark_key : str
        HLA campaign benchmark.
    models : list[str]
        Canonical scored model identities.
    bins : LengthBins
        Reference length bins for the HLA class.
    deleaked : bool
        Select the held-out or full reference population.

    Returns
    -------
    tuple
        Reference PSM counts, backbone recovery and per-model length metrics.
    """
    frames = load_scored_frames(benchmark_key, models, deleaked=deleaked)
    return summarize_lengths(frames, bins)


if __name__ == "__main__":
    typer.run(save_scores)
