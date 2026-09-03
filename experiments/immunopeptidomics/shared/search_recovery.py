"""Search recovery and confidence-matched AlphaNovo yield panels for PXD006939.

MSFragger supplies the search peptide set, so search recovery measures the de novo side only. The
confidence-yield panel calibrates AlphaNovo score cutoffs by exact agreement on held-out search PSMs, then
applies each cutoff to two unique 8--25mer cohorts: held-out search peptides recovered exactly and
predictions from unidentified spectra retained in the audited production FASTAs. The latter are candidate
search-space entries, not independently validated identifications.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic
from experiments.immunopeptidomics.shared.eval_model import sha256_file
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    GT_COLOR,
    MODEL_DISPLAY,
    model_color,
    save_tile,
)

CONFIDENCE_LENGTH_RANGE = (8, 25)
CONFIDENCE_TARGET_PRECISIONS = tuple(np.linspace(0.90, 1.00, 101))
CONFIDENCE_YIELD_COLUMNS = (
    "target_precision",
    "score_threshold",
    "empirical_precision",
    "calibration_psms",
    "calibration_exact_psms",
    "recovered_search_peptides",
    "beyond_search_candidates",
    "search_peptide_denominator",
    "production_fasta_additions",
    "eligible_candidate_peptides",
)
FASTA_ADDITION_HEADER_PREFIX = b">a|alphanovo_"
MAX_CONFIDENCE_TARGETS = 1_001
PER_RUN_FASTA_SETTINGS = {
    "score_filter": None,
    "use_anchor_bags": True,
    "mass_equiv": True,
    "require_full_coverage": False,
    "remove_precursor_penalty": False,
    "substring_collapse": True,
    "il_normalization": True,
    "fragment_base_types": None,
    "max_fragment_charge": 2,
    "fragment_intensity_threshold": 0.0,
    "max_anchor_bag_length": 50,
}


def _peptide_set(values: pd.Series) -> set[str]:
    peptides = set(values.dropna().astype(str))
    peptides.discard("")
    return peptides


def _recovery_summary_from_sets(search_peptides: set[str], predicted_peptides: set[str]) -> dict[str, int]:
    return {
        "search_peptides": len(search_peptides),
        "predicted_peptides": len(predicted_peptides),
        "recovered_search_peptides": len(predicted_peptides & search_peptides),
    }


def _load_json_object(path: Path) -> dict[str, Any]:
    """Read one JSON object, rejecting missing, malformed, or non-object payloads."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read audited FASTA metadata {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"audited FASTA metadata must be a JSON object: {path}")
    return payload


def _validate_run_summary(path: Path, payload: dict[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
    """Validate one completed run summary."""
    if payload.get("status") != "complete":
        raise ValueError(f"FASTA run is not complete: {path}")
    if payload.get("settings") != PER_RUN_FASTA_SETTINGS:
        raise ValueError(f"FASTA run has unexpected filter settings: {path}")
    rawbase = str(payload.get("rawbase", ""))
    hla_class = str(payload.get("hla_class", ""))
    if not rawbase or rawbase != path.stem:
        raise ValueError(f"FASTA run identity does not match its summary filename: {path}")
    if hla_class not in {"hla1", "hla2"} or hla_class != path.parent.name:
        raise ValueError(f"FASTA run class does not match its summary directory: {path}")
    stats = {str(key): int(value) for key, value in payload["filter_stats"].items()}
    output = cast("dict[str, Any]", payload["output"])
    additions = stats["appended"]
    if additions < 0 or int(output["appended_records"]) != additions:
        raise ValueError(f"FASTA run summary/output appended counts disagree: {path}")
    if int(output["records"]) != int(output["source_records"]) + additions:
        raise ValueError(f"FASTA run output record count is inconsistent: {path}")
    return stats, output


def _validated_bundle_payloads(root: Path, hla_class: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a complete audited bundle and return one class of summaries."""
    audit = _load_json_object(root / "audit.json")
    if audit.get("status") != "complete" or audit.get("errors") != []:
        raise ValueError(f"per-run FASTA audit is not complete: {root / 'audit.json'}")
    expected_by_class = {str(key): int(value) for key, value in audit["runs_by_class"].items()}
    if hla_class not in expected_by_class:
        raise ValueError(f"hla_class must be one of {sorted(expected_by_class)}, got {hla_class!r}")
    paths = sorted((root / "summary").glob("*/*.json"))
    expected_runs = int(audit["runs_expected"])
    run_totals = (int(audit["runs_manifest"]), int(audit["runs_complete"]), sum(expected_by_class.values()))
    if len(paths) != expected_runs or run_totals != (expected_runs, expected_runs, expected_runs):
        raise ValueError(
            f"per-run FASTA bundle is incomplete: summaries={len(paths)}, expected={expected_runs}, "
            f"manifest/complete/by-class={run_totals}"
        )

    selected: list[dict[str, Any]] = []
    rawbases: set[str] = set()
    actual_by_class = dict.fromkeys(expected_by_class, 0)
    filter_totals = {str(key): 0 for key in audit["filter_stats"]}
    output_records = 0
    output_bytes = 0
    for path in paths:
        payload = _load_json_object(path)
        stats, output = _validate_run_summary(path, payload)
        rawbase = str(payload["rawbase"])
        if rawbase in rawbases:
            raise ValueError(f"per-run FASTA bundle contains duplicate rawbase {rawbase!r}")
        rawbases.add(rawbase)
        actual_by_class[str(payload["hla_class"])] += 1
        for key in filter_totals:
            filter_totals[key] += stats[key]
        output_records += int(output["records"])
        output_bytes += int(output["bytes"])
        if payload["hla_class"] == hla_class:
            selected.append(payload)
    if actual_by_class != expected_by_class or filter_totals != audit["filter_stats"]:
        raise ValueError("per-run FASTA identities or filter totals disagree with audit.json")
    if output_records != int(audit["output_records"]) or output_bytes != int(audit["output_bytes"]):
        raise ValueError("per-run FASTA output totals disagree with audit.json")
    return audit, selected


def _fasta_tail_sequences(
    path: Path,
    reference_size_bytes: int,
    expected_records: int,
    expected_size_bytes: int,
    expected_sha256: str,
) -> set[str]:
    """Read only the synthetic records after the repeated reference prefix."""
    if path.stat().st_size != expected_size_bytes:
        raise ValueError(f"FASTA output size disagrees with its audit: {path}")
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"FASTA output digest disagrees with its audit: {path}")
    with path.open("rb") as handle:
        handle.seek(reference_size_bytes)
        lines = handle.read().splitlines()
    if len(lines) != 2 * expected_records:
        raise ValueError(f"FASTA output has {len(lines) // 2} additions; expected {expected_records}: {path}")
    sequences: set[str] = set()
    for index in range(expected_records):
        header = lines[2 * index]
        sequence = lines[2 * index + 1]
        if not header.startswith(FASTA_ADDITION_HEADER_PREFIX):
            raise ValueError(f"FASTA output has a non-AlphaNovo tail record: {path}")
        if not sequence.isalpha() or not sequence.isupper():
            raise ValueError(f"FASTA output has an invalid peptide sequence: {path}")
        sequences.add(sequence.decode("ascii"))
    return sequences


def load_fasta_additions(artifact_root: str | Path, hla_class: str) -> set[str]:
    """Load unique production-filtered peptide additions from one audited HLA-class bundle.

    Each output is streamed once to verify its audit digest, then only the 67 MB of synthetic tails are
    materialized; the repeated 2.8 GB of reference prefixes never enter memory.
    """
    root = Path(artifact_root)
    audit, payloads = _validated_bundle_payloads(root, hla_class)
    reference = Path(str(audit["reference_fasta"]))
    reference_size_bytes = reference.stat().st_size
    if sha256_file(reference) != audit["reference_sha256"]:
        raise ValueError(f"reference FASTA digest disagrees with audit.json: {reference}")
    additions: set[str] = set()
    records = 0
    for payload in payloads:
        output = cast("dict[str, Any]", payload["output"])
        expected_records = int(output["appended_records"])
        additions.update(
            _fasta_tail_sequences(
                Path(str(output["path"])),
                reference_size_bytes,
                expected_records,
                int(output["bytes"]),
                str(output["sha256"]),
            )
        )
        records += expected_records
    logger.info(f"loaded {len(additions):,} unique {hla_class} additions from {records:,} audited FASTA records")
    return additions


def recovery_counts(
    spectra_by_model: Mapping[str, pd.DataFrame] | Iterable[tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Build exact search-peptide recovery counts over one shared denominator.

    Parameters
    ----------
    spectra_by_model : Mapping[str, pd.DataFrame] or Iterable[tuple[str, pd.DataFrame]]
        Model keys paired with shared-denominator spectrum tables. An iterable is consumed once, allowing
        callers to score and release one model at a time.

    Returns
    -------
    pd.DataFrame
        Per-model counts, ordered from lowest to highest recovery.

    Raises
    ------
    ValueError
        If no models are supplied or their search-peptide sets differ.
    """
    items = (
        cast("Mapping[str, pd.DataFrame]", spectra_by_model).items()
        if isinstance(spectra_by_model, Mapping)
        else spectra_by_model
    )
    reference_model: str | None = None
    reference: set[str] | None = None
    mismatched = []
    rows = []
    for model, frame in items:
        if reference_model is None:
            reference_model = model
        missing = {"pep_gt", "pep_pred"} - set(frame.columns)
        if missing:
            raise ValueError(f"spectrum table lacks required columns: {sorted(missing)}")
        search_peptides = _peptide_set(frame["pep_gt"])
        if reference is None:
            reference = search_peptides
        elif search_peptides != reference:
            mismatched.append(model)
        predicted_peptides = _peptide_set(frame["pep_pred"])
        rows.append({"model": model, **_recovery_summary_from_sets(search_peptides, predicted_peptides)})
    if reference_model is None:
        raise ValueError("at least one model spectrum table is required")
    if mismatched:
        raise ValueError(
            f"models do not share one search-peptide denominator: {reference_model} differs from {mismatched}"
        )
    return pd.DataFrame(rows).set_index("model").sort_values("recovered_search_peptides")


def draw_recovery_counts(ax: plt.Axes, recovery: pd.DataFrame, title: str = "De novo vs search") -> None:
    """Draw exact unique search-peptide recovery counts per model.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    recovery : pd.DataFrame
        Output of :func:`recovery_counts`.
    title : str
        Panel title.
    """
    denominator_values = set(recovery["search_peptides"])
    if len(denominator_values) != 1:
        raise ValueError(f"recovery table has multiple search denominators: {sorted(denominator_values)}")
    denominator = int(next(iter(denominator_values)))
    if denominator <= 0:
        raise ValueError(f"search-peptide denominator must be positive, got {denominator}")

    counts = recovery["recovered_search_peptides"]
    ys = list(range(len(counts)))
    ax.barh(ys, counts.to_numpy(), color=[model_color(k) for k in counts.index], height=0.68, zorder=3)
    label_offset = denominator * 0.018
    for y, count in zip(ys, counts.to_numpy(), strict=True):
        ax.text(
            count + label_offset,
            y,
            f"{count:,} ({count / denominator:.1%})",
            va="center",
            fontsize=plot_settings.axes["tick_size"],
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([MODEL_DISPLAY[k] for k in counts.index])
    ax.set_xlim(0, denominator * 1.22)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel(f"unique search peptides recovered (of {denominator:,})")
    ax.set_title(title)
    ax.grid(axis="x", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def _calibration_thresholds(
    calibration_spectra: pd.DataFrame,
    length_range: tuple[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build cumulative exact-PSM precision at every observed score threshold."""
    required = {"pep_gt", "pep_pred", "score"}
    if missing := required - set(calibration_spectra.columns):
        raise ValueError(f"calibration spectra lack required columns: {sorted(missing)}")
    low, high = length_range
    if low <= 0 or high < low:
        raise ValueError(f"invalid peptide length range: {length_range}")
    scored = calibration_spectra[
        calibration_spectra["pep_gt"].str.len().between(low, high) & calibration_spectra["pep_pred"].ne("")
    ].copy()
    scored["score"] = pd.to_numeric(scored["score"], errors="coerce")
    scored = scored[np.isfinite(scored["score"])].sort_values("score", ascending=False, kind="stable")
    if scored.empty:
        raise ValueError("confidence calibration has no finite scored PSMs")
    scored["exact"] = scored["pep_pred"].eq(scored["pep_gt"])
    grouped = scored.groupby("score", sort=False)["exact"].agg(["size", "sum"])
    thresholds = pd.DataFrame(
        {
            "score_threshold": grouped.index.to_numpy(dtype=np.float64),
            "calibration_psms": grouped["size"].cumsum().to_numpy(dtype=np.int64),
            "calibration_exact_psms": grouped["sum"].cumsum().to_numpy(dtype=np.int64),
        }
    )
    thresholds["empirical_precision"] = thresholds["calibration_exact_psms"] / thresholds["calibration_psms"]
    return thresholds, scored


def _peptide_max_scores(frame: pd.DataFrame, peptide_column: str) -> np.ndarray:
    """Return ascending finite maximum scores for unique peptides."""
    scores = pd.to_numeric(frame["score"], errors="coerce")
    finite_mask = np.isfinite(scores)
    finite = frame.loc[finite_mask, [peptide_column]].copy()
    finite["score"] = scores[finite_mask]
    return finite.groupby(peptide_column)["score"].max().sort_values().to_numpy(dtype=np.float64)


def _counts_at_thresholds(max_scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Count peptide maxima meeting each score threshold."""
    if max_scores.ndim != 1 or thresholds.ndim != 1:
        raise ValueError("score arrays must be one-dimensional")
    if len(max_scores) == 0:
        return np.zeros(len(thresholds), dtype=np.int64)
    return len(max_scores) - np.searchsorted(max_scores, thresholds, side="left")


def _precision_frontier(thresholds: pd.DataFrame, target_precisions: Sequence[float]) -> pd.DataFrame:
    """Select the largest-yield threshold attaining each requested calibration precision."""
    targets = np.asarray(target_precisions, dtype=np.float64)
    if not 1 <= len(targets) <= MAX_CONFIDENCE_TARGETS:
        raise ValueError(f"target precision count must be in [1, {MAX_CONFIDENCE_TARGETS}]")
    if not np.isfinite(targets).all() or (targets <= 0).any() or (targets > 1).any():
        raise ValueError("target precisions must be finite values in (0, 1]")
    if len(targets) > 1 and (np.diff(targets) <= 0).any():
        raise ValueError("target precisions must be strictly increasing")
    empirical = thresholds["empirical_precision"].to_numpy(dtype=np.float64)
    reversed_empirical = np.where(np.isnan(empirical[::-1]), -np.inf, empirical[::-1])
    reverse_max = np.maximum.accumulate(reversed_empirical)
    reverse_indices = np.searchsorted(reverse_max, targets, side="left")
    attained = reverse_indices < len(empirical)
    if not attained.all():
        first_unattained = targets[~attained][0]
        raise ValueError(f"no score threshold attains requested precision {first_unattained:.3%} or higher")
    selected_indices = len(empirical) - 1 - reverse_indices
    frontier = thresholds.iloc[selected_indices].copy().reset_index(drop=True)
    frontier.insert(0, "target_precision", targets)
    return frontier


def confidence_yield_curve(
    calibration_spectra: pd.DataFrame,
    full_search_labels: pd.DataFrame,
    predictions: pd.DataFrame,
    fasta_additions: set[str],
    *,
    target_precisions: Sequence[float] = CONFIDENCE_TARGET_PRECISIONS,
) -> pd.DataFrame:
    """Count recovered search peptides and beyond-search candidates at matched AlphaNovo score cutoffs.

    Precision is calibrated only on held-out labelled spectra. Candidate eligibility uses the complete
    search truth: identified scans and every peptide reported anywhere by the search are vetoed before
    intersecting with the audited production FASTA additions. Candidate precision is not inferred.
    """
    thresholds, calibration = _calibration_thresholds(calibration_spectra, CONFIDENCE_LENGTH_RANGE)
    exact = calibration[calibration["exact"]]
    recovered_scores = _peptide_max_scores(exact, "pep_gt")
    novel = ds.novel_on_unidentified(predictions, full_search_labels, length_range=CONFIDENCE_LENGTH_RANGE)
    candidates = novel[novel["pep_pred"].isin(fasta_additions)]
    candidate_scores = _peptide_max_scores(candidates, "pep_pred")
    frontier = _precision_frontier(thresholds, target_precisions)
    score_thresholds = frontier["score_threshold"].to_numpy(dtype=np.float64)
    frontier["recovered_search_peptides"] = _counts_at_thresholds(recovered_scores, score_thresholds)
    frontier["beyond_search_candidates"] = _counts_at_thresholds(candidate_scores, score_thresholds)
    frontier["search_peptide_denominator"] = calibration["pep_gt"].nunique()
    frontier["production_fasta_additions"] = len(fasta_additions)
    frontier["eligible_candidate_peptides"] = len(candidate_scores)
    return frontier.loc[:, CONFIDENCE_YIELD_COLUMNS]


def draw_confidence_yield(
    ax: plt.Axes,
    curve: pd.DataFrame,
    title: str = "Confidence-matched yield",
) -> None:
    """Draw unique search recovery and beyond-search candidate yield at matched score cutoffs."""
    required = {"target_precision", "recovered_search_peptides", "beyond_search_candidates"}
    if missing := required - set(curve.columns):
        raise ValueError(f"confidence-yield table lacks required columns: {sorted(missing)}")
    if curve.empty:
        raise ValueError("confidence-yield table is empty")
    x = curve["target_precision"].to_numpy(dtype=np.float64)
    recovered = curve["recovered_search_peptides"].to_numpy(dtype=np.float64)
    candidates = curve["beyond_search_candidates"].to_numpy(dtype=np.float64)
    if (np.diff(x) <= 0).any() or (recovered < 0).any() or (candidates < 0).any():
        raise ValueError("confidence-yield values are not ordered non-negative curves")
    recovered_line = ax.plot(x, recovered, color=GT_COLOR, linewidth=plot_settings.linewidths["large"], zorder=3)[0]
    recovered_line.set_gid("confidence-search-recovered")
    candidate_line = ax.plot(
        x,
        candidates,
        color=model_color("alphanovo"),
        linewidth=plot_settings.linewidths["large"],
        zorder=3,
    )[0]
    candidate_line.set_gid("confidence-beyond-search")
    label_index = len(x) // 5
    search_label = ax.text(x[label_index], recovered[label_index], "Recovered", color=GT_COLOR, va="top")
    search_label.set_gid("confidence-search-label")
    candidate_label = ax.text(
        x[label_index],
        candidates[label_index],
        "Candidates",
        color=model_color("alphanovo"),
        va="bottom",
    )
    candidate_label.set_gid("confidence-candidate-label")
    ax.set_xlim(0.897, 1.003)
    ax.set_ylim(0, max(float(recovered.max()), float(candidates.max()), 1.0) * 1.14)
    ax.set_xticks((0.90, 0.95, 1.00))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Minimum exact precision\non held-out search PSMs")
    ax.set_ylabel("Unique 8-25mer peptides")
    ax.set_title(title)
    ax.grid(axis="both", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def save_recovery_and_confidence_yield_panels(
    recovery: pd.DataFrame,
    confidence_yield: pd.DataFrame,
    name: str,
    suffix: str,
) -> list[Path]:
    """Save variant-specific recovery and confidence-matched yield panels."""
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.82))
    draw_recovery_counts(ax, recovery)
    fig.tight_layout()
    written = [save_tile(fig, f"{name}_denovo_vs_search{suffix}")]
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.78))
    draw_confidence_yield(ax, confidence_yield)
    fig.tight_layout()
    confidence_path = save_tile(fig, f"{name}_confidence_yield{suffix}")
    write_csv_atomic(confidence_yield, confidence_path.with_suffix(".csv"))
    written.append(confidence_path)
    plt.close(fig)
    return written
