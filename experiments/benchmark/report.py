"""Single-file HTML report of every benchmark figure, built from real results."""

from __future__ import annotations

import html
import multiprocessing
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.gallery_data import BootstrapEvidence, aggregate_dataset_intervals, load_bootstrap_evidence
from experiments.benchmark.gallery_figures import POOLED_REGIME
from experiments.benchmark.plotting import FIGURE_FORMATS, HEADLINE_CELLS, PR_COMPARISON_CELLS, ordered_models
from experiments.benchmark.pr_reporting import (
    PrBootstrapConfig,
    PrCurveRequirements,
    PrCurveSettings,
    load_cell_pr_curves,
    load_mgf_spectrum_counts,
    load_species_pr_curves,
)
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import HEADLINE_METRICS as METRICS
from experiments.benchmark.staging import bench_root, normalize_species
from external_model_evals._common import publishes_fdr

_PR_CURVE_SETTINGS = PrCurveSettings(n_points=400, bootstrap=PrBootstrapConfig())
# Scored metric CSVs preserve four decimal places; cache-derived bootstrap
# points retain full precision. Half a display unit is therefore equivalent.
DIRECT_POINT_ATOL = 5.1e-5

# Headline metrics count every emitted prediction. The legacy confidence>=0
# gate is model-dependent (AlphaNovo, AdaNovo, and any log-probability scorer
# can emit negative values), so using it would silently discard predictions
# from only part of the field.

METRIC_LABELS = {
    "pep_recall": "Peptide mass recall",
    "pep_precision": "Peptide mass precision",
    "aa_recall": "Residue mass recall",
    "aa_precision": "Residue mass precision",
    "fdr_recall": "Retrospective mass recall at FDR",
}

# The model this report is built to showcase. It gets deliberate visual emphasis
# everywhere — a bold, highlighted table row and a thicker on-top curve — so a
# reader never has to hunt for it among the baselines.
ALPHANOVO = "AlphaNovo"

MetricStatus = Literal["observed", "missing", "not_applicable", "not_evaluated"]


CLEAVAGE_COVERAGE_DEFINITION = (
    "Sequence coverage is the fraction of peptide backbone cleavage sites with at least one matching b- or y-ion "
    "at charge 1+ or 2+ within the fragment-mass tolerance. It describes observable spectral evidence and is not "
    "a model score."
)


NORD = {
    "bg": "#2e3440",
    "card": "#3b4252",
    "border": "#4c566a",
    "text": "#d8dee9",
    "head": "#eceff4",
    "accent": "#88c0d0",
    "good": "#a3be8c",
    "warn": "#ebcb8b",
    "bad": "#bf616a",
}


@dataclass(frozen=True)
class FigureRecord:
    """Narrative and exported assets for one report figure.

    Parameters
    ----------
    slug : str
        Stable HTML anchor for the figure.
    title : str
        Human-readable figure title.
    question : str
        Scientific question answered by the figure.
    takeaway : str
        One-sentence reading of the primary result.
    interpretation : str
        Guidance for interpreting the visual encodings.
    caveat : str
        Coverage or scope limitation that travels with the figure.
    alt : str
        Descriptive alternative text for the PNG preview.
    paths : dict[str, Path]
        Export paths keyed by ``pdf`` and ``png``.
    section : str
        ``race``, ``main``, or ``supplement``.
    dataset : str or None
        Dataset key, or ``None`` when the figure spans datasets.
    species : str or None
        Species key, or ``None`` when the figure spans species.
    metric : str or None
        Metric key, or ``None`` when the figure spans metrics.
    variant : str
        Stable figure-variant key within the hierarchy.
    """

    slug: str
    title: str
    question: str
    takeaway: str
    interpretation: str
    caveat: str
    alt: str
    paths: dict[str, Path]
    section: Literal["race", "main", "supplement"]
    dataset: str | None = None
    species: str | None = None
    metric: str | None = None
    variant: str = "legacy"


def load_long(root: Path) -> pd.DataFrame:
    """Read the master table and reshape it to one row per (model, cell, species).

    Parameters
    ----------
    root : Path
        Benchmark root directory containing ``master_table.csv``.

    Returns
    -------
    pd.DataFrame
        Columns: model, dataset, species, plus one column per key of
        :data:`METRICS`. Species names are normalised, so the same species does
        not appear twice under different capitalisation.
    """
    long = pd.read_csv(root / "master_table.csv")
    long["species"] = long["species"].map(normalize_species)
    keep = long[long["metric"].isin(METRICS.values())]
    wide = keep.pivot_table(
        index=["model", "dataset", "species"],
        columns="metric",
        values="value",
        aggfunc="mean",
    ).reset_index()
    return wide.rename(columns={v: k for k, v in METRICS.items()})


def expected_grid(models: Mapping[str, ModelSpec] | Sequence[str], cells: dict, root: Path) -> pd.DataFrame:
    """Enumerate every configured (model, cell, species) tuple.

    Species per cell are the union of configured MGF files, observed
    master-table rows, and missing species recorded in ``coverage.csv``. The
    union is always checked against the recorded expected count, so an
    incomplete but reachable MGF directory cannot silently shrink ``N``.

    Parameters
    ----------
    models : Mapping[str, ModelSpec] or Sequence[str]
        Model registry, or model names when every pair is applicable.
    cells : dict
        Dataset cells keyed by cell key.
    root : Path
        Benchmark root directory (for ``coverage.csv`` fallback).

    Returns
    -------
    pd.DataFrame
        Columns: model, dataset, species, applicable.
    """
    model_specs = models if isinstance(models, Mapping) else dict.fromkeys(models)
    coverage_path = root / "coverage.csv"
    coverage = pd.read_csv(coverage_path) if coverage_path.exists() else pd.DataFrame()
    master_path = root / "master_table.csv"
    master = (
        pd.read_csv(master_path, usecols=["dataset", "species"])
        if master_path.exists()
        else pd.DataFrame(columns=["dataset", "species"])
    )

    rows = []
    for cell in cells.values():
        mgf_dir = Path(cell.mgf_dir)
        discovered = {normalize_species(path.stem) for path in mgf_dir.glob("*.mgf")} if mgf_dir.exists() else set()
        observed = {
            normalize_species(value) for value in master.loc[master["dataset"].eq(cell.key), "species"].dropna()
        }
        cell_coverage = coverage[coverage["cell"].eq(cell.key)] if not coverage.empty else pd.DataFrame()
        missing = {
            normalize_species(value)
            for entry in cell_coverage.get("missing_species", pd.Series(dtype=str)).dropna()
            for value in str(entry).split(";")
            if value
        }
        species = sorted(discovered | observed | missing)
        expected_counts = pd.to_numeric(cell_coverage.get("expected", pd.Series(dtype=float)), errors="coerce").dropna()
        unique_expected = sorted({int(value) for value in expected_counts})
        if len(unique_expected) > 1:
            raise ValueError(
                f"{cell.key}: coverage.csv records inconsistent expected species counts: {unique_expected}"
            )
        if unique_expected and len(species) != unique_expected[0]:
            raise ValueError(
                f"{cell.key}: expected {unique_expected[0]} species but reconstructed {len(species)} "
                "from MGF files, master_table.csv, and coverage.csv"
            )
        if not species:
            raise ValueError(
                f"{cell.key}: cannot reconstruct the expected species set from MGF files, "
                "master_table.csv, or coverage.csv"
            )
        for model, spec in model_specs.items():
            applicable = spec is None or spec.applies_to(cell.key)
            rows.extend(
                {
                    "model": model,
                    "dataset": cell.key,
                    "species": species_name,
                    "applicable": applicable,
                }
                for species_name in species
            )
    return pd.DataFrame(rows)


def metric_status(model: str, metric: str, value: float, *, applicable: bool = True) -> MetricStatus:
    """Classify whether a benchmark metric is observed or unavailable.

    Parameters
    ----------
    model : str
        Model name.
    metric : str
        Metric key from :data:`METRICS`.
    value : float
        Observed value or a missing value.
    applicable : bool, optional
        Whether this checkpoint may be evaluated on the dataset cell.

    Returns
    -------
    MetricStatus
        ``"observed"`` when an applicable value is present,
        ``"not_applicable"`` for an invalid checkpoint/cell pair,
        ``"not_evaluated"`` for a metric excluded by publication policy, and
        ``"missing"`` otherwise.
    """
    if not applicable:
        return "not_applicable"
    if metric == "fdr_recall" and not publishes_fdr(model_name=model):
        return "not_evaluated"
    if pd.notna(value):
        return "observed"
    return "missing"


def merge_expected_results(grid: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Merge real results onto the expected benchmark grid without imputation.

    Parameters
    ----------
    grid : pd.DataFrame
        Expected model, dataset, and species combinations.
    real : pd.DataFrame
        Observed metric values keyed by the same identity columns.

    Returns
    -------
    pd.DataFrame
        Expected combinations with real metric values, missing values preserved
        as ``NaN``, and one explicit ``status_<metric>`` column per metric.
    """
    keys = ["model", "dataset", "species"]
    table = grid.merge(real, on=keys, how="left")
    if "applicable" not in table:
        table["applicable"] = True
    for metric in METRICS:
        if metric not in table:
            table[metric] = np.nan
        table.loc[~table["applicable"], metric] = np.nan
        statuses = [
            metric_status(row.model, metric, getattr(row, metric), applicable=row.applicable)
            for row in table.itertuples()
        ]
        table[f"status_{metric}"] = statuses
        table.loc[pd.Series(statuses, index=table.index).eq("not_evaluated"), metric] = np.nan
    return table


def _require_applicable_interval(table: pd.DataFrame, position: int, direct_key: tuple[str, ...]) -> None:
    if not bool(table.iloc[position]["applicable"]):
        raise ValueError(f"direct bootstrap interval is for a non-applicable model/cell: {'/'.join(direct_key)}")


def _require_interval_columns(table: pd.DataFrame, direct: pd.DataFrame, keys: tuple[str, ...]) -> None:
    required_table = {*keys, "applicable", *METRICS, *(f"status_{metric}" for metric in METRICS)}
    required_direct = {*keys, "metric", "point", "ci_low", "ci_high"}
    missing_table = sorted(required_table.difference(table.columns))
    missing_direct = sorted(required_direct.difference(direct.columns))
    if not (missing_table or missing_direct):
        return

    details = []
    if missing_table:
        details.append(f"table: {', '.join(missing_table)}")
    if missing_direct:
        details.append(f"direct intervals: {', '.join(missing_direct)}")
    raise ValueError(f"cannot reconcile direct intervals; missing columns ({'; '.join(details)})")


def _reconcile_direct_interval(
    table: pd.DataFrame,
    positions: dict[tuple[str, ...], int],
    row: tuple[object, ...],
) -> None:
    model, dataset, species, raw_metric, raw_point, raw_low, raw_high = row
    identity = (str(model), str(dataset), str(species))
    metric = str(raw_metric)
    direct_key = (*identity, metric)
    if identity not in positions:
        raise ValueError(f"direct bootstrap interval is outside benchmark grid: {'/'.join(direct_key)}")
    if metric not in METRICS:
        raise ValueError(f"unknown direct bootstrap metric: {metric}")
    if metric == "fdr_recall" and not publishes_fdr(model_name=identity[0]):
        return
    point, low, high = float(raw_point), float(raw_low), float(raw_high)
    finite_bounds = np.isfinite((low, high)).all() and 0 <= low <= high <= 1
    unavailable_bounds = np.isnan((low, high)).all()
    if not np.isfinite(point) or not 0 <= point <= 1 or not (finite_bounds or unavailable_bounds):
        raise ValueError(f"invalid direct bootstrap interval: {'/'.join(direct_key)}")

    position = positions[identity]
    _require_applicable_interval(table, position, direct_key)
    current = float(table.iloc[position][metric])
    status = str(table.iloc[position][f"status_{metric}"])
    if status == "observed" and np.isfinite(current):
        if not np.isclose(current, point, rtol=0.0, atol=DIRECT_POINT_ATOL):
            raise ValueError(
                f"stale bootstrap point disagrees with current master table for {'/'.join(direct_key)}: "
                f"master={current:.17g}, bootstrap={point:.17g}"
            )
        return
    table.iloc[position, table.columns.get_loc(metric)] = point
    table.iloc[position, table.columns.get_loc(f"status_{metric}")] = "observed"


def reconcile_direct_intervals(table: pd.DataFrame, direct: pd.DataFrame) -> pd.DataFrame:
    """Reconcile bootstrap intervals without replacing current observations.

    Missing master-table metrics are filled from validated bootstrap points.
    Existing observations are retained when the bootstrap point agrees within
    :data:`DIRECT_POINT_ATOL`; a disagreement is treated as a stale bundle.
    Nonestimable intervals retain NaN bounds. Percentile bounds need not contain
    the observed point, so reconciliation never clips them to force containment.

    Parameters
    ----------
    table : pandas.DataFrame
        Current master-table metrics and statuses.
    direct : pandas.DataFrame
        Direct bootstrap points and confidence intervals.

    Returns
    -------
    pandas.DataFrame
        Reconciled copy of ``table``.

    Raises
    ------
    ValueError
        If interval keys or values are invalid, or a bootstrap point disagrees
        with an observed current metric.
    """
    if direct.empty:
        return table.copy()

    keys = ("model", "dataset", "species")
    _require_interval_columns(table, direct, keys)

    reconciled = table.copy()
    positions = {
        tuple(str(value) for value in row): position
        for position, row in enumerate(reconciled.loc[:, keys].itertuples(index=False, name=None))
    }
    if len(positions) != len(reconciled):
        raise ValueError("benchmark table has duplicate model/dataset/species rows")

    for row in direct.loc[:, (*keys, "metric", "point", "ci_low", "ci_high")].itertuples(index=False, name=None):
        _reconcile_direct_interval(reconciled, positions, row)
    return reconciled


def _exclude_bootstrap_metrics(evidence: BootstrapEvidence, excluded: Sequence[str]) -> BootstrapEvidence:
    excluded_metrics = set(excluded)
    unknown = excluded_metrics.difference(METRICS)
    if unknown:
        raise ValueError(f"unknown excluded bootstrap metrics: {sorted(unknown)}")
    if not excluded_metrics and evidence.direct.empty and not evidence.replicates:
        return evidence
    if evidence.direct.empty:
        direct = evidence.direct.copy()
    else:
        direct_keep = ~evidence.direct["metric"].isin(excluded_metrics)
        direct_keep &= pd.Series(
            [
                metric != "fdr_recall" or publishes_fdr(model_name=str(model))
                for model, metric in evidence.direct[["model", "metric"]].itertuples(index=False, name=None)
            ],
            index=evidence.direct.index,
        )
        direct = evidence.direct.loc[direct_keep].copy()
    return BootstrapEvidence(
        direct=direct,
        replicates={
            key: values
            for key, values in evidence.replicates.items()
            if key[-1] not in excluded_metrics and (key[-1] != "fdr_recall" or publishes_fdr(model_name=str(key[-2])))
        },
        provenance=evidence.provenance.copy(),
    )


def build_table(root: Path) -> pd.DataFrame:
    """Merge real metrics onto the expected grid while preserving missingness.

    Parameters
    ----------
    root : Path
        Benchmark root directory.

    Returns
    -------
    pd.DataFrame
        The full expected grid with one real-valued column and one explicit
        status column per metric.
    """
    real = load_long(root)
    models = load_models(CFG / "models.yaml")
    cells = load_datasets(CFG / "datasets.yaml")
    grid = expected_grid(models, cells, root)

    return merge_expected_results(grid, real)


def load_quality(
    root: Path,
    cell: str,
    expected_mgf_dir: Path | None = None,
) -> pd.DataFrame | None:
    """Read a provenance-validated spectral-quality CSV for one cell.

    Parameters
    ----------
    root : Path
        Benchmark root that may contain the quality CSV.
    cell : str
        Benchmark cell represented by the quality analysis.
    expected_mgf_dir : Path, optional
        Configured source MGF directory. When omitted, it is loaded from the
        benchmark dataset registry.

    Returns
    -------
    pd.DataFrame | None
        Normalized quality data with source metadata in ``attrs``, or ``None``
        when no candidate has a matching provenance sidecar.
    """
    from experiments.benchmark.spectral_quality import (
        quality_metadata_path,
        validate_quality_metadata,
    )

    if expected_mgf_dir is None:
        cells = load_datasets(CFG / "datasets.yaml")
        expected_mgf_dir = cells[cell].mgf_dir

    # The nine-species quality CSVs are keyed by species-set (nine_balanced),
    # while the cell key carries the suite version (nine_species); accept both.
    alias = cell.replace("nine_v2", "nine")
    names = dict.fromkeys([f"spectral_quality_{cell}.csv", f"spectral_quality_{alias}.csv"])
    for name in names:
        for candidate in (root / name, Path("docs") / name):
            if not candidate.exists():
                continue
            metadata_path = quality_metadata_path(candidate)
            if not metadata_path.exists():
                logger.warning(f"{candidate}: provenance sidecar is missing; omitting spectral-quality figure")
                continue
            try:
                metadata = validate_quality_metadata(metadata_path, expected_mgf_dir, cell, fragment_matching=True)
            except (KeyError, OSError, TypeError, ValueError) as error:
                logger.warning(f"{candidate}: provenance validation failed ({error}); omitting spectral-quality figure")
                continue
            frame = pd.read_csv(candidate)
            frame["species"] = frame["species"].map(normalize_species)
            if "frac_tryptic" in frame.columns:
                frame["digest_class"] = frame.apply(
                    lambda r: digest_class(r["frac_tryptic"], r["frac_phospho"]), axis=1
                )
            frame.attrs["source_path"] = candidate
            frame.attrs["metadata"] = metadata
            return frame
    return None


def load_sequence_coverage(
    root: Path,
    cell: str,
    expected_mgf_dir: Path | None = None,
) -> pd.DataFrame | None:
    """Read a provenance-validated full sequence-coverage distribution."""
    from experiments.benchmark.spectral_quality import validate_sequence_coverage_artifact

    if expected_mgf_dir is None:
        expected_mgf_dir = load_datasets(CFG / "datasets.yaml")[cell].mgf_dir
    name = f"sequence_coverage_{cell}.csv"
    for candidate in (root / name, Path("docs") / name):
        if not candidate.exists():
            continue
        try:
            metadata = validate_sequence_coverage_artifact(
                candidate,
                expected_mgf_dir,
                cell=cell,
                tol=0.05,
            )
            frame = pd.read_csv(candidate)
        except (KeyError, OSError, TypeError, ValueError) as error:
            logger.warning(
                f"{candidate}: full sequence-coverage provenance validation failed ({error}); "
                "omitting the violin figure"
            )
            continue
        frame["species"] = frame["species"].map(normalize_species)
        frame.attrs["source_path"] = candidate
        frame.attrs["metadata"] = metadata
        return frame
    return None


def digest_class(frac_tryptic: float, frac_phospho: float) -> str:
    """Label a species' predominant digest regime.

    Phospho is tested first because a phospho-enriched sample (N. crassa here) is
    still fully tryptic — the enrichment is the salient property, not the enzyme.
    """
    if frac_phospho >= 0.5:
        return "phospho-rich"
    if frac_tryptic < 0.5:
        return "non-tryptic"
    return "tryptic"


def load_digest_profile(
    root: Path,
    cell: str,
    expected_mgf_dir: Path | None = None,
) -> pd.DataFrame | None:
    """Read a provenance-validated per-species PTM and C-terminal digest profile."""
    from experiments.benchmark.spectral_quality import (
        quality_metadata_path,
        validate_quality_metadata,
    )

    if expected_mgf_dir is None:
        expected_mgf_dir = load_datasets(CFG / "datasets.yaml")[cell].mgf_dir
    name = f"digest_profile_{cell}.csv"
    for candidate in (root / name, Path("docs") / name):
        if not candidate.exists():
            continue
        metadata_path = quality_metadata_path(candidate)
        if not metadata_path.exists():
            logger.warning(f"{candidate}: provenance sidecar is missing; omitting the digest-profile figure")
            continue
        if os.environ.get("ALPHANOVO_TRUST_LOCAL_ARTIFACTS"):
            # The sidecar pins resolved cluster paths and nanosecond mtimes of the MGF
            # tree, so a copied checkout can never satisfy it. Opting out trusts the
            # local CSV as-is; unset -- the default -- validation runs exactly as before.
            logger.warning(f"{candidate}: trusting local digest profile without provenance validation")
            metadata = {}
        else:
            try:
                metadata = validate_quality_metadata(metadata_path, expected_mgf_dir, cell, fragment_matching=False)
            except (KeyError, OSError, TypeError, ValueError) as error:
                logger.warning(
                    f"{candidate}: provenance validation failed ({error}); omitting the digest-profile figure"
                )
                continue
        frame = pd.read_csv(candidate)
        frame["species"] = frame["species"].map(normalize_species)
        frame.attrs["source_path"] = candidate
        frame.attrs["metadata"] = metadata
        return frame
    return None


def species_lead_takeaway(
    table: pd.DataFrame,
    cell: str,
    metric: str,
    focal_model: str = ALPHANOVO,
) -> str:
    """Summarize per-species metric leaders without a hard-coded claim.

    Parameters
    ----------
    table : pd.DataFrame
        Benchmark table with model, dataset, species, metric, and status
        columns.
    cell : str
        Dataset cell to summarize.
    metric : str
        Metric column whose per-species leaders are compared.
    focal_model : str, default="AlphaNovo"
        Model emphasized in the resulting sentence.

    Returns
    -------
    str
        Data-derived count of species led by the focal model and any models
        leading the remaining comparisons.

    Raises
    ------
    ValueError
        If the cell has no observed values for the metric.
    """
    from experiments.benchmark.plotting import ordered_models

    status_column = f"status_{metric}"
    required = {"model", "dataset", "species", metric, status_column}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Benchmark table is missing required columns: {', '.join(missing)}")
    observed = table[table["dataset"].eq(cell) & table[status_column].eq("observed") & table[metric].notna()]
    if observed.empty:
        raise ValueError(f"{cell}: no observed {metric} values")

    focal_leads = 0
    compared_species = 0
    other_leaders: set[str] = set()
    for _, species_rows in observed.groupby("species", sort=True):
        compared_species += 1
        best = float(species_rows[metric].max())
        leaders = set(species_rows.loc[np.isclose(species_rows[metric], best), "model"])
        if focal_model in leaders:
            focal_leads += 1
        else:
            other_leaders.update(leaders)

    metric_label = METRIC_LABELS.get(metric, metric.replace("_", " ")).lower()
    sentence = f"{focal_model} has the highest {metric_label} in {focal_leads} of {compared_species} species"
    remaining = compared_species - focal_leads
    if remaining:
        leaders = ", ".join(ordered_models(other_leaders))
        noun = "comparison" if remaining == 1 else "comparisons"
        verb = "leads" if len(other_leaders) == 1 else "lead"
        sentence += f"; {leaders} {verb} the remaining {noun}"
    return f"{sentence}."


def _export_record(  # noqa: PLR0913 - narrative fields travel together with each exported figure
    fig: plt.Figure,
    output_dir: Path,
    *,
    filename: str,
    slug: str,
    title: str,
    question: str,
    takeaway: str,
    interpretation: str,
    caveat: str,
    alt: str,
    section: Literal["race", "main", "supplement"],
    dataset: str | None,
    species: str | None,
    metric: str | None,
    variant: str,
) -> FigureRecord:
    """Export one figure and pair it with its report narrative."""
    from experiments.benchmark.plotting import export_figure_bundle

    paths = export_figure_bundle(fig, filename, output_dir)
    plt.close(fig)
    return FigureRecord(
        slug=slug,
        title=title,
        question=question,
        takeaway=takeaway,
        interpretation=interpretation,
        caveat=caveat,
        alt=alt,
        paths=paths,
        section=section,
        dataset=dataset,
        species=species,
        metric=metric,
        variant=variant,
    )


# Panel tasks reference the big frames through this rather than carrying them. The pool forks, so a
# child inherits whatever is here copy-on-write and pickles nothing: `table`, `direct` and the PR
# curve frames are the same objects for all 147 panels, and shipping them per task would pay for the
# whole catalog's data once per panel.
_PANEL_SHARED: dict[str, object] = {}


@dataclass(frozen=True)
class _SharedRef:
    """A stand-in for a value the worker reads from :data:`_PANEL_SHARED` instead of unpickling."""

    name: str


def _resolve_panel_arg(value: object) -> object:
    return _PANEL_SHARED[value.name] if isinstance(value, _SharedRef) else value


def _panel_export_task(task: tuple[Callable[..., object], tuple, Path, dict]) -> tuple[list[FigureRecord], float]:
    """Build one panel, or one builder's stack of panels, and export it in the calling process.

    Panels are built here rather than handed in already drawn because a matplotlib figure cannot
    cross a process boundary. Only the plotting function, its arguments and the narrative fields
    travel out; only FigureRecords of paths and strings travel back.

    Construction is 81% of a catalog render (307.9 s of 378.6 s measured) against 15% for savefig,
    so the pool has to own the build, not just the write.

    Returns the records with the seconds they cost, because a pool is only ever as fast as its
    slowest task and that panel is invisible from the outside.
    """
    plot_fn, plot_args, output_dir, record_fields = task
    started = time.perf_counter()
    result = plot_fn(*(_resolve_panel_arg(argument) for argument in plot_args))
    # Dispatch on the shape the builder returned, not on isinstance(Figure): a builder may return a
    # stack of figures, and tests substitute stand-ins that are not Figure instances.
    if isinstance(result, list | tuple):
        records = _export_stack_records(result, output_dir, **record_fields)
    else:
        records = [_export_record(result, output_dir, **record_fields)]
    return records, time.perf_counter() - started


def _log_panel_timings(timings: Sequence[tuple[str, float]], workers: int, wall: float) -> None:
    """Report where a panel batch spent its time, and what is capping it.

    Permanent rather than a profiling session: an unmeasured stage is where the time hides, and a
    pool cannot finish before its slowest single task no matter how many workers it is given.
    """
    if not timings:
        return
    total = sum(seconds for _, seconds in timings)
    slowest = sorted(timings, key=lambda item: -item[1])
    floor = slowest[0][1]
    logger.info(
        f"completed {len(timings)} panel task(s) in {wall:.1f} s wall on {workers} worker(s): "
        f"{total:.1f} s of task work, slowest task {floor:.1f} s"
    )
    for name, seconds in slowest[:5]:
        logger.info(f"  {seconds:7.1f} s  {100 * seconds / total:5.1f}%  {name}")
    if workers > 1 and floor > wall * 0.5:
        logger.warning(
            f"one task is {100 * floor / wall:.0f}% of this batch's wall time ({slowest[0][0]}): "
            "more workers cannot help until that panel is split"
        )


def _run_panel_tasks(
    tasks: Sequence[tuple[Callable[..., object], tuple, Path, dict]],
    workers: int,
) -> list[FigureRecord]:
    """Export a batch of independent panels, in parallel when asked.

    Order is preserved regardless of worker count, so the catalog reads the same either way.

    The pool is forked explicitly rather than left to the platform default: the workers depend on
    inheriting :data:`_PANEL_SHARED`, which spawn and forkserver would not give them.
    """
    assert workers >= 1, "worker count must be positive"
    if not tasks:
        return []
    assert all(len(task) == 4 for task in tasks), "every panel task is (plot_fn, args, output_dir, fields)"
    worker_count = min(workers, len(tasks))
    started = time.perf_counter()
    if worker_count == 1:
        results = [_panel_export_task(task) for task in tasks]
    else:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as pool:
            results = list(pool.map(_panel_export_task, tasks))
    wall = time.perf_counter() - started
    _log_panel_timings(
        [(task[3]["filename"], seconds) for task, (_, seconds) in zip(tasks, results, strict=True)],
        worker_count,
        wall,
    )
    return [record for records, _ in results for record in records]


def _export_stack_records(
    figures: Sequence[plt.Figure],
    output_dir: Path,
    *,
    filename: str,
    slug: str,
    **fields,
) -> list[FigureRecord]:
    """Export a builder's stacks, numbering the names only when it produced several."""
    return [
        _export_record(
            figure,
            output_dir,
            filename=filename if len(figures) == 1 else f"{filename}_stack{index}",
            slug=slug if len(figures) == 1 else f"{slug}-stack{index}",
            **fields,
        )
        for index, figure in enumerate(figures, start=1)
    ]


def _regime_panel_records(  # noqa: PLR0913 - each panel is identified by every axis it spans
    direct: pd.DataFrame,
    pooled: pd.DataFrame,
    table: pd.DataFrame,
    digest: pd.DataFrame,
    species_order: Sequence[str],
    output_dir: Path,
    workers: int = 1,
) -> list[FigureRecord]:
    """Export every cell of the digest-regime summary as its own labelled figure.

    The composite grid suppresses model names on every column but the first and
    shares one legend, which makes a single cell unusable on its own. Each panel
    is re-exported standalone with model rows, its own status legend, and the
    composite's axes box aspect so panels stack without rescaling.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated per-species bootstrap summaries.
    pooled : pandas.DataFrame
        Validated spectrum-pooled regime bootstrap summaries.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    digest : pandas.DataFrame
        Long-format per-species PTM and C-terminal digest profile.
    species_order : collections.abc.Sequence[str]
        Species considered, grouped into regime columns.
    output_dir : pathlib.Path
        Directory receiving the PDF and PNG bundles.
    workers : int, default=1
        Processes building and writing panels. Panel construction is 81% of a catalog
        render, so this is where the time is; one is serial.

    Returns
    -------
    list[FigureRecord]
        One record per metric-by-regime panel, then per digest-row panel.
    """
    from experiments.benchmark.gallery_figures import (
        plot_regime_digest_panel,
        plot_regime_metric_panel,
        regime_column_key,
        regime_columns,
    )

    columns = regime_columns(digest, list(species_order))
    tasks: list[tuple] = []
    for column in columns:
        key = regime_column_key(column[1], is_species=column[2])
        column_label = _display_name(key) if column[2] else "pooled non-tryptic species"
        source = (
            "its own per-species backbone-cluster bootstrap"
            if column[2]
            else "the shared backbone-cluster bootstrap over concatenated non-tryptic species"
        )
        for metric, metric_label in METRIC_LABELS.items():
            tasks.append(
                (
                    plot_regime_metric_panel,
                    (_SharedRef("direct"), _SharedRef("pooled"), _SharedRef("table"), "five_deleaked", column, metric),
                    output_dir,
                    {
                        "filename": f"five_deleaked_regime_panel_{key}_{metric}",
                        "slug": f"regime-panel-{key.replace('_', '-')}-{metric.replace('_', '-')}",
                        "title": f"{_display_name(key)}: {metric_label.lower()}",
                        "question": f"How do the models compare on {metric_label.lower()} for {column_label}?",
                        "takeaway": (
                            f"One column of the digest-regime summary on its own axes, with every model named and "
                            f"the interval taken from {source}."
                        ),
                        "interpretation": (
                            "Bars are point estimates and whiskers are two-sided 95% percentile intervals on a fixed "
                            "zero-to-one axis; the axes box matches the composite so panels stack without rescaling."
                        ),
                        "caveat": (
                            "Unavailable model values keep their explicit status mark and have no numeric position. "
                            f"Digest profile source: {digest.attrs['source_path']}."
                        ),
                        "alt": f"Model rows of {metric_label.lower()} with bootstrap intervals for {column_label}.",
                        "section": "supplement",
                        "dataset": "five_deleaked",
                        "species": key if column[2] else None,
                        "metric": metric,
                        "variant": f"regime-panel-{key.replace('_', '-')}",
                    },
                )
            )
        for kind, row_label, description in (
            ("cterm", "C-terminal residues", "C-terminal residue composition"),
            ("ptm", "modified fraction", "fraction of peptides carrying any modification"),
        ):
            tasks.append(
                (
                    plot_regime_digest_panel,
                    (digest, column, kind),
                    output_dir,
                    {
                        "filename": f"five_deleaked_regime_panel_{key}_{kind}",
                        "slug": f"regime-panel-{key.replace('_', '-')}-{kind}",
                        "title": f"{_display_name(key)}: {row_label}",
                        "question": f"What is the {description} of {column_label}?",
                        "takeaway": f"The composite's {row_label} row for one regime, on its own axes.",
                        "interpretation": (
                            "Peptide fractions are pooled across the column's species by peptide count, on a fixed "
                            "zero-to-one axis."
                        ),
                        "caveat": (
                            "The C-terminal residue distribution stands in for the protease; the benchmark records no "
                            f"enzyme name. Digest profile source: {digest.attrs['source_path']}."
                        ),
                        "alt": f"{row_label.capitalize()} bar for {column_label}.",
                        "section": "supplement",
                        "dataset": "five_deleaked",
                        "species": key if column[2] else None,
                        "metric": None,
                        "variant": f"regime-panel-{key.replace('_', '-')}",
                    },
                )
            )
    return _run_panel_tasks(tasks, workers)


def build_species_race_records(
    table: pd.DataFrame,
    output_dir: Path,
    intervals: pd.DataFrame | None = None,
    datasets: Sequence[str] = HEADLINE_CELLS,
    workers: int = 1,
) -> list[FigureRecord]:
    """Export every metric-by-dataset species race in configured order."""
    return _run_panel_tasks(_species_race_tasks(table, output_dir, intervals, datasets), workers)


def _species_race_tasks(
    table: pd.DataFrame,
    output_dir: Path,
    intervals: pd.DataFrame | None = None,
    datasets: Sequence[str] = HEADLINE_CELLS,
) -> list[tuple]:
    """Queue every metric-by-dataset species race without rendering it.

    Split from the runner so a caller assembling a larger catalog can interleave these with its own
    tasks in one ordered list. Rendering races eagerly while deferring the rest is what reordered
    the catalog once already: the records came out grouped by kind instead of by dataset.
    """
    from experiments.benchmark.publication_figures import availability_header, plot_species_race

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple] = []
    for cell in datasets:
        for metric, metric_label in METRIC_LABELS.items():
            interval_note = ""
            if intervals is not None:
                selected_intervals = intervals[intervals["dataset"].eq(cell) & intervals["metric"].eq(metric)]
                if not selected_intervals.empty:
                    replicate_counts = selected_intervals["num_replicates"].unique()
                    seeds = selected_intervals["seed"].unique()
                    if len(replicate_counts) != 1 or len(seeds) != 1:
                        raise ValueError("race intervals must share one replicate count and seed")
                    minimum_n = int(selected_intervals["n_spectra"].min())
                    maximum_n = int(selected_intervals["n_spectra"].max())
                    n_text = f"N={minimum_n:,}" if minimum_n == maximum_n else f"N={minimum_n:,} to {maximum_n:,}"
                    interval_note = (
                        " Horizontal lines are two-sided 95% "
                        f"{'/'.join(sorted(selected_intervals['resampling_unit'].unique()))}-resampling "
                        "percentile intervals "
                        f"(replicates={int(replicate_counts[0]):,}, seed={int(seeds[0])}, {n_text} spectra)."
                    )
            header, _ = availability_header(table, metric, cell)
            coverage_note = header.replace("\n", "; ")
            if not coverage_note:
                coverage_note = "Every expected model-species result shown in this race is observed."
            cell_label = _display_name(cell)
            tasks.append(
                (
                    # partial, not a lambda: a process pool pickles the callable, and a module-level
                    # function bound with partial survives that where a closure does not.
                    partial(plot_species_race, intervals=intervals),
                    (_SharedRef("table"), metric, cell),
                    output_dir,
                    {
                        "filename": f"{cell}_race_{metric}",
                        "slug": f"race-{metric.replace('_', '-')}-{cell.replace('_', '-')}",
                        "title": f"{cell_label}: {metric_label.lower()} race",
                        "question": f"Which model leads {metric_label.lower()} for each species in {cell_label.lower()}?",
                        "takeaway": species_lead_takeaway(table, cell, metric),
                        "interpretation": (
                            "Each species is one row on a fixed zero-to-one axis. The neutral line spans the observed "
                            "model range, colored dots are measured results, and the outer ring marks the row leader."
                            f"{interval_note}"
                        ),
                        "caveat": (
                            f"{coverage_note} Missing, partial, and structurally unavailable models are disclosed in "
                            "the figure header and are never drawn at a numeric position."
                        ),
                        "alt": (
                            f"Species-level head-to-head {metric_label.lower()} race for {cell_label}, with observed "
                            "model dots, neutral ranges, and rings around the leaders."
                        ),
                        "section": "race",
                        "dataset": cell,
                        "species": None,
                        "metric": metric,
                        "variant": "race",
                    },
                )
            )
    return tasks


def discover_supplementary_records(output_dir: Path) -> list[FigureRecord]:
    """Discover complete real-data figure bundles from legacy experiments.

    Parameters
    ----------
    output_dir : Path
        Root containing supplementary PDF and PNG bundles.

    Returns
    -------
    list[FigureRecord]
        Narrative records for known bundles only when all three static formats
        exist and are nonempty.
    """
    specifications = (
        {
            "stem": "speed/speed_comparison",
            "slug": "throughput-comparison",
            "dataset": None,
            "species": None,
            "metric": None,
            "variant": "throughput-comparison",
            "title": "Inference throughput",
            "question": "How many spectra per second does each evaluated model process on the shared 65,557-spectrum workload?",
            "takeaway": "PiPrimeNovo is fastest in this run; AlphaNovo processes 225.3 spectra per second, between Casanovo and InstaNovo.",
            "interpretation": "Bar height is measured end-to-end throughput on the common workload, with exact values printed above each model.",
            "caveat": "Throughput depends on the recorded hardware and inference configuration and should travel with that provenance in the manuscript.",
            "alt": "Bar chart comparing spectra per second for AlphaNovo, Casanovo, InstaNovo, and PiPrimeNovo.",
        },
        {
            "stem": "nine_species_peak_sensitivity/nine_species_peptide_recall_peak_sensitivity",
            "slug": "peak-count-sensitivity",
            "dataset": None,
            "species": None,
            "metric": "pep_recall",
            "variant": "peak-count-sensitivity",
            "title": "Peak-count sensitivity by species",
            "question": "How sensitive is nine-species peptide recall to the number of retained spectrum peaks?",
            "takeaway": "Increasing AlphaNovo from 150 peaks produces broad gains that generally level off between the higher peak-count settings.",
            "interpretation": "AlphaNovo peak settings share one model hue with increasing opacity; the solid green bars provide the matched InstaNovo reference.",
            "caveat": "Both series come from the historical nine-species v1 peak-count experiment, which ran on a de-leaked split that the suite no longer reports; the panel is retained as historical evidence, not as a current benchmark cell.",
            "alt": "Nine-species peptide-recall bars compare four AlphaNovo peak settings with an observed InstaNovo reference.",
        },
        {
            "stem": "n_peaks_coverage/nine_species_coverage_n_peaks_test_pep_acc",
            "slug": "peak-coverage-ablation",
            "dataset": None,
            "species": None,
            "metric": None,
            "variant": "peak-coverage-ablation",
            "title": "Peak-count and coverage ablation",
            "question": "How do input peak count and peak-coverage filtering affect peptide accuracy across species?",
            "takeaway": "The ablation shows that peak preprocessing effects are species-dependent and are not captured by one global mean.",
            "interpretation": "Model hue separates AlphaNovo from Casanovo; opacity distinguishes the three AlphaNovo preprocessing settings without patterned outlines.",
            "caveat": "This panel reports the historical experiment's peptide-accuracy metric and preprocessing settings, not the headline mass-matched recall metric.",
            "alt": "Species-grouped bars compare peptide accuracy across three AlphaNovo preprocessing settings and a Casanovo baseline.",
        },
        {
            "stem": "metaproteomics_fdr/fdr_peptide_upset",
            "slug": "metaproteomics-peptide-overlap-upset",
            "dataset": None,
            "species": None,
            "metric": None,
            "variant": "metaproteomics-peptide-overlap-upset",
            "title": "Metaproteomics peptide-set overlap",
            "question": "Which PXD006939 peptide identifications are shared or unique across AlphaNovo, InstaNovo, and database search?",
            "takeaway": "The dominant intersections include 11,299 peptides shared by all three methods and substantial method-specific peptide sets.",
            "interpretation": "The UpSet matrix links each intersection-size bar to the contributing methods and scales better than area-based overlap diagrams.",
            "caveat": "Set overlap describes complementarity after the experiment's FDR control; it does not establish that method-specific peptides are all correct.",
            "alt": "UpSet plot of peptide identifications from AlphaNovo, InstaNovo, and database search in PXD006939.",
        },
        {
            "stem": "metaproteomics_fdr/fdr_peptide_venn",
            "slug": "metaproteomics-peptide-overlap-venn",
            "dataset": None,
            "species": None,
            "metric": None,
            "variant": "metaproteomics-peptide-overlap-venn",
            "title": "Metaproteomics overlap geometry",
            "question": "How can the same three-method peptide overlap be presented as an intuitive assembly-ready schematic?",
            "takeaway": "AlphaNovo contributes 8,670 unique peptides while sharing 11,299 peptides with both InstaNovo and database search.",
            "interpretation": "Region labels report exact set counts; translucent areas are schematic and should not be interpreted as proportional evidence strength.",
            "caveat": "This is an alternate rendering of the UpSet evidence, included for figure-assembly flexibility rather than as an independent analysis.",
            "alt": "Three-set Venn diagram of AlphaNovo, InstaNovo, and database-search peptide identifications in PXD006939.",
        },
    )
    records = []
    for specification in specifications:
        stem_name = specification["stem"]
        assert isinstance(stem_name, str), "supplementary artifact stem must be text"
        stem = output_dir / stem_name
        paths = {suffix: stem.with_suffix(f".{suffix}") for suffix in FIGURE_FORMATS}
        if not all(path.exists() and path.stat().st_size for path in paths.values()):
            continue
        records.append(
            FigureRecord(
                slug=specification["slug"],
                title=specification["title"],
                question=specification["question"],
                takeaway=specification["takeaway"],
                interpretation=specification["interpretation"],
                caveat=specification["caveat"],
                alt=specification["alt"],
                paths=paths,
                section="supplement",
                dataset=specification["dataset"],
                species=specification["species"],
                metric=specification["metric"],
                variant=specification["variant"],
            )
        )
    return records


def _pr_panel_membership(
    root: Path,
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    expected_species: Mapping[str, set[str]],
    cells: Sequence[str],
) -> list[str]:
    notes = []
    for cell in cells:
        plotted = ordered_models(frames.get(cell, {}))
        exported = set()
        incomplete = {}
        expected = {normalize_species(value) for value in expected_species[cell]}
        for path in (root / "psm").glob(f"*_{cell}.csv"):
            model = path.name[: -len(f"_{cell}.csv")]
            exported.add(model)
            psm_species = {
                normalize_species(value) for value in pd.read_csv(path, usecols=["species"])["species"].dropna()
            }
            if psm_species != expected:
                incomplete[model] = (len(psm_species & expected), len(expected))
        unsweepable = ordered_models(exported.difference(plotted).difference(incomplete))
        note = f"{_display_name(cell)}: {', '.join(plotted) if plotted else 'no plotted models'}"
        if incomplete:
            partial = ", ".join(
                f"{model} {incomplete[model][0]}/{incomplete[model][1]}" for model in ordered_models(incomplete)
            )
            note += f"; incomplete export omitted: {partial}"
        if unsweepable:
            note += f"; export present but insufficient score variation: {', '.join(unsweepable)}"
        notes.append(note)
    return notes


def _gallery_records(  # noqa: PLR0913 - each catalog input stays explicit
    table: pd.DataFrame,
    output_dir: Path,
    bootstrap_evidence: BootstrapEvidence,
    aggregate_intervals: pd.DataFrame,
    dataset_species: Mapping[str, Sequence[str]],
    workers: int = 1,
) -> list[FigureRecord]:
    """Export one standalone model-bar panel per species and metric."""
    from experiments.benchmark.gallery_figures import bar_legend_statuses, plot_bar_legend, plot_model_bars

    tasks: list[tuple] = []
    direct = bootstrap_evidence.direct
    for dataset, configured_species in dataset_species.items():
        species_order = list(configured_species)
        # One ordered list per dataset -- races, then bars, then the key -- so the emitted record
        # order matches the serial build exactly. pool.map preserves input order; the input order
        # is what has to be right.
        tasks.extend(_species_race_tasks(table, output_dir, direct, datasets=(dataset,)))
        dataset_label = _display_name(dataset)
        cell_models = ordered_models(table.loc[table["dataset"].eq(dataset), "model"].dropna())
        for species in species_order:
            species_label = _display_name(species)
            for metric, metric_label in METRIC_LABELS.items():
                aggregate_rows = aggregate_intervals[
                    aggregate_intervals["dataset"].eq(dataset) & aggregate_intervals["metric"].eq(metric)
                ]
                tasks.append(
                    (
                        plot_model_bars,
                        (_SharedRef("direct"), _SharedRef("table"), dataset, species, metric),
                        output_dir,
                        {
                            "filename": f"{dataset}_bars_{species}_{metric}",
                            "slug": (
                                f"{dataset.replace('_', '-')}-{species.replace('_', '-')}-"
                                f"{metric.replace('_', '-')}-model-bars"
                            ),
                            "title": f"{dataset_label}: {species_label} {metric_label.lower()}",
                            "question": f"How do models compare on {metric_label.lower()} for {species_label}?",
                            "takeaway": (
                                "One composable panel carries every model for a single species and metric. "
                                f"{len(aggregate_rows)} dataset-level aggregate interval rows accompany the direct evidence."
                            ),
                            "interpretation": (
                                "Bar height is the measured point and whiskers show two-sided 95% percentile intervals."
                            ),
                            "caveat": "Unavailable model values retain their explicit status and have no numeric position.",
                            "alt": f"Model bars of {metric_label.lower()} for {species_label} in {dataset_label}.",
                            "section": "supplement",
                            "dataset": dataset,
                            "species": species,
                            "metric": metric,
                            "variant": "model-bars",
                        },
                    )
                )
        statuses = bar_legend_statuses(direct, table, dataset, species_order)
        tasks.append(
            (
                plot_bar_legend,
                (cell_models, statuses),
                output_dir,
                {
                    "filename": f"{dataset}_bars_legend",
                    "slug": f"{dataset.replace('_', '-')}-bar-legend",
                    "title": f"{dataset_label}: model-bar key",
                    "question": f"Which model colours and availability glyphs do the {dataset_label} panels use?",
                    "takeaway": "The key ships as its own figure so it can be placed once beside a panel grid.",
                    "interpretation": "Entries are listed in the benchmark's stable model order, then availability glyphs.",
                    "caveat": "The key lists every model configured for this dataset, including models absent from a panel.",
                    "alt": f"Single-column key of model colours and availability glyphs for {dataset_label}.",
                    "section": "supplement",
                    "dataset": dataset,
                    "species": None,
                    "metric": None,
                    "variant": "bar-legend",
                },
            )
        )
    return _run_panel_tasks(tasks, workers)


def _publish_panel_shared(
    table: pd.DataFrame,
    bootstrap_evidence: BootstrapEvidence | None,
    pooled_evidence: pd.DataFrame | None,
) -> None:
    """Publish the frames every panel reads, before any pool forks.

    Workers inherit these copy-on-write, so a frame is never pickled once per panel. Absent evidence
    is left unpublished rather than stored as None: a task that asks for it should fail on the
    missing key, not draw an empty panel.
    """
    _PANEL_SHARED.clear()
    _PANEL_SHARED["table"] = table
    if bootstrap_evidence is not None:
        _PANEL_SHARED["direct"] = bootstrap_evidence.direct
    if pooled_evidence is not None:
        _PANEL_SHARED["pooled"] = pooled_evidence


def build_figure_catalog(  # noqa: PLR0912, PLR0913, PLR0915 - one ordered catalog owns all variants
    table: pd.DataFrame,
    root: Path,
    output_dir: Path,
    supplementary_dir: Path | None = None,
    bootstrap_evidence: BootstrapEvidence | None = None,
    aggregate_intervals: pd.DataFrame | None = None,
    dataset_species: Mapping[str, Sequence[str]] | None = None,
    pooled_evidence: pd.DataFrame | None = None,
    workers: int = 1,
) -> list[FigureRecord]:
    """Build and export the main and supplementary benchmark figure suite.

    Parameters
    ----------
    table : pd.DataFrame
        Real-only benchmark table from :func:`build_table`.
    root : Path
        Benchmark suite root containing per-PSM exports and quality tables.
    output_dir : Path
        Directory receiving PDF and PNG assets.
    supplementary_dir : Path, optional
        Directory containing complete real-data bundles from the migrated
        experiment figures.
    bootstrap_evidence : BootstrapEvidence, optional
        Validated direct bootstrap summaries, replicates, and provenance.
    aggregate_intervals : pandas.DataFrame, optional
        Dataset-level intervals aggregated from the same evidence.
    dataset_species : mapping, optional
        Configured dataset and species order for exhaustive records.
    pooled_evidence : pandas.DataFrame, optional
        Spectrum-pooled digest-regime bootstrap summaries. Required whenever the
        five-species digest profile and bootstrap evidence are both present.

    Returns
    -------
    list[FigureRecord]
        Ordered figure catalog for the HTML report.
    """
    from experiments.benchmark.publication_figures import (
        plot_availability_matrix,
        plot_benchmark_landscape,
        plot_challenging_generalization,
        plot_challenging_generalization_means,
        plot_precision_coverage_panel,
        plot_precision_recall_panel,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    # Published before any pool forks so workers inherit these copy-on-write instead of unpickling
    # one copy per panel. Set here, at the single entry point, rather than by each builder.
    _publish_panel_shared(table, bootstrap_evidence, pooled_evidence)
    # Every composite panel is queued here and rendered in one pool at the end, so the few large
    # atlases parallelise against each other instead of running back to back. Measured: they carry
    # 273 s of a 381 s serial render.
    catalog_tasks: list[tuple] = []
    gallery_inputs = (bootstrap_evidence, aggregate_intervals, dataset_species)
    if all(value is None for value in gallery_inputs):
        records = build_species_race_records(table, output_dir)
    elif any(value is None for value in gallery_inputs):
        raise ValueError("bootstrap_evidence, aggregate_intervals, and dataset_species must be supplied together")
    else:
        assert bootstrap_evidence is not None
        assert aggregate_intervals is not None
        assert dataset_species is not None
        records = _gallery_records(
            table,
            output_dir,
            bootstrap_evidence,
            aggregate_intervals,
            dataset_species,
            workers=workers,
        )

    catalog_tasks.append(
        (
            plot_benchmark_landscape,
            (_SharedRef("table"),),
            output_dir,
            {
                "filename": "benchmark_landscape",
                "slug": "benchmark-landscape",
                "title": "Benchmark landscape",
                "question": "Which models lead each headline generalization benchmark?",
                "takeaway": "Four aligned panels compare the headline datasets directly while preserving result completeness.",
                "interpretation": "Each numeric point is the mean peptide recall across every expected species in that dataset; "
                "partial results are not averaged into a numeric position.",
                "caveat": "No result is marked with a multiplication sign; partial coverage is labeled by its "
                "observed/expected species count.",
                "alt": "Four aligned dot panels compare complete-species mean peptide recall across the headline "
                "benchmark datasets, with explicit no-result and partial-coverage indicators.",
                "section": "main",
                "dataset": None,
                "species": None,
                "metric": "pep_recall",
                "variant": "benchmark-landscape",
            },
        )
    )

    five_deleaked_mgf = load_datasets(CFG / "datasets.yaml")["five_deleaked"].mgf_dir
    coverage = load_sequence_coverage(root, "five_deleaked", expected_mgf_dir=five_deleaked_mgf)
    if coverage is not None:
        metadata = coverage.attrs["metadata"]
        totals = metadata["counts"]
        per_species = "; ".join(
            f"{_display_name(Path(item['name']).stem)}: {item['counts']['scorable']:,} scorable, "
            f"{item['counts']['skipped']:,} excluded"
            for item in metadata["files"]
        )
        catalog_tasks.append(
            (
                plot_challenging_generalization,
                (_SharedRef("table"), coverage),
                output_dir,
                {
                    "filename": "challenging_generalization",
                    "slug": "challenging-generalization",
                    "title": "Generalization beyond tryptic spectra",
                    "question": "Where does model separation emerge under unfamiliar digestion and modification regimes?",
                    "takeaway": species_lead_takeaway(table, "five_deleaked", "pep_recall"),
                    "interpretation": "Model-colored recall marks align with neutral per-spectrum sequence-coverage violins. "
                    "Each violin shows the full distribution, with a thick interquartile interval and median mark.",
                    "caveat": f"{CLEAVAGE_COVERAGE_DEFINITION} The validated artifact contains "
                    f"{totals['scorable']:,} scorable spectra from {totals['total']:,} total; "
                    f"{totals['skipped']:,} unparseable or unscorable annotations were excluded, never set to zero. "
                    f"Per species — {per_species}. Source: {coverage.attrs['source_path']} from the configured "
                    f"five_deleaked MGF directory; tolerance={metadata['tolerance_da']} Da; the per-file SHA-256 "
                    "manifest and artifact schema were validated.",
                    "alt": "Aligned panels compare model peptide recall across four test organisms with neutral horizontal "
                    "distributions of per-spectrum sequence coverage, interquartile intervals, and medians.",
                    "section": "main",
                    "dataset": "five_deleaked",
                    "species": None,
                    "metric": "pep_recall",
                    "variant": "challenging-generalization",
                },
            )
        )
    else:
        logger.warning(
            "validated five_deleaked full sequence coverage is unavailable; omitting the main violin figure "
            "without falling back to sampled means"
        )

    quality = load_quality(root, "five_deleaked", expected_mgf_dir=five_deleaked_mgf)
    if quality is not None and not quality.empty:
        quality_metadata = quality.attrs["metadata"]
        quality_parameters = quality_metadata["parameters"]
        quality_source = quality.attrs["source_path"]
        catalog_tasks.append(
            (
                plot_challenging_generalization_means,
                (_SharedRef("table"), quality),
                output_dir,
                {
                    "filename": "challenging_generalization_means",
                    "slug": "challenging-generalization-means",
                    "title": "Generalization context as species means",
                    "question": "How does the full-distribution view compare with the earlier species-mean assembly?",
                    "takeaway": species_lead_takeaway(table, "five_deleaked", "pep_recall"),
                    "interpretation": "This Illustrator-oriented alternative preserves the earlier neutral species-mean bars; "
                    "the main figure uses the validated full per-spectrum distributions.",
                    "caveat": f"{CLEAVAGE_COVERAGE_DEFINITION} Species "
                    "with small or selectively retained subsets should be interpreted with their QC context. "
                    f"Source: {quality_source} from the configured five_deleaked MGF set; "
                    f"sample={quality_parameters['sample']}, tolerance={quality_parameters['tol']} Da, "
                    f"seed={quality_parameters['seed']}; the SHA-256 source manifest was validated.",
                    "alt": "Aligned panels compare model peptide recall across four test organisms with sequence coverage "
                    "and tryptic, non-tryptic, or phospho-rich labels.",
                    "section": "supplement",
                    "dataset": "five_deleaked",
                    "species": None,
                    "metric": "pep_recall",
                    "variant": "challenging-generalization-means",
                },
            )
        )
    else:
        logger.warning("five_deleaked sampled spectral quality is unavailable; omitting the supplementary mean figure")

    digest = load_digest_profile(root, "five_deleaked", expected_mgf_dir=five_deleaked_mgf)
    test_species = dataset_species.get("five_deleaked") if dataset_species is not None else None
    if digest is not None and bootstrap_evidence is not None and test_species:
        from experiments.benchmark.gallery_figures import plot_five_species_regime_summary, plot_five_species_summary

        if pooled_evidence is None:
            raise ValueError(
                "pooled_evidence is required to draw the digest-regime summary; run "
                "`experiments.benchmark.bootstrap_metrics run-pooled` for the five_deleaked non-tryptic regime"
            )

        catalog_tasks.append(
            (
                plot_five_species_summary,
                (bootstrap_evidence.direct, _SharedRef("table"), digest, "five_deleaked", test_species),
                output_dir,
                {
                    "filename": "five_deleaked_species_summary",
                    "slug": "four-test-species-summary",
                    "title": "Four test species: benchmark and digestion profile",
                    "question": "How does each test organism's model performance relate to its digestion regime and PTM "
                    "enrichment?",
                    "takeaway": "Every configured test species is shown across two stacks: five benchmark-metric rows, "
                    "then its PTM breakdown and C-terminal residue fingerprint.",
                    "interpretation": "Columns are species in configured order. The first stack is per-model point-and-interval bars "
                    "for each benchmark metric; the second gives the fraction of peptides carrying each "
                    "modification and the C-terminal residue distribution.",
                    "caveat": "The C-terminal residue distribution stands in for the protease; the benchmark records no "
                    f"enzyme name. Digest profile source: {digest.attrs['source_path']} with a validated SHA-256 "
                    "MGF manifest.",
                    "alt": "Four-test-species benchmark-metric bars, then per-species PTM breakdowns and C-terminal "
                    "residue distributions.",
                    "section": "supplement",
                    "dataset": "five_deleaked",
                    "species": None,
                    "metric": None,
                    "variant": "four-test-species-summary",
                },
            )
        )
        catalog_tasks.append(
            (
                plot_five_species_regime_summary,
                (
                    bootstrap_evidence.direct,
                    pooled_evidence,
                    _SharedRef("table"),
                    digest,
                    "five_deleaked",
                    test_species,
                ),
                output_dir,
                {
                    "filename": "five_deleaked_regime_summary",
                    "slug": "four-test-species-regime-summary",
                    "title": "Four test species: compact digest-regime profile",
                    "question": "How do the models compare across digest regimes when non-tryptic species are pooled?",
                    "takeaway": "A compressed companion to the per-species summary: non-tryptic species are pooled into one "
                    "column, with a single C-terminal residue bar and a single modified-fraction bar per regime.",
                    "interpretation": "Columns are digest regimes (non-tryptic species pooled, then phospho-rich and tryptic "
                    "species). Metric bars show per-model point estimates with two-sided 95% backbone-cluster bootstrap "
                    "percentile intervals; the lower rows give the pooled C-terminal residue composition and the "
                    "fraction of peptides carrying any modification.",
                    "caveat": "The pooled point is spectrum-weighted across the concatenated non-tryptic species; shared "
                    "backbones are resampled together rather than treated as independent spectra. Retrospective "
                    "recall at FDR uses one confidence ranking across the pooled cell. Digest profile source: "
                    f"{digest.attrs['source_path']} with a validated SHA-256 MGF manifest.",
                    "alt": "Compact regime-column grid of model metric bars over pooled C-terminal residue and "
                    "modified-fraction bars.",
                    "section": "supplement",
                    "dataset": "five_deleaked",
                    "species": None,
                    "metric": None,
                    "variant": "four-test-species-regime-summary",
                },
            )
        )
        records.extend(
            _regime_panel_records(
                bootstrap_evidence.direct,
                pooled_evidence,
                table,
                digest,
                list(test_species),
                output_dir,
                workers=workers,
            )
        )
    else:
        logger.warning("five_deleaked digest profile or bootstrap evidence unavailable; omitting the summary figure")

    configured_cells = load_datasets(CFG / "datasets.yaml")
    expected_pr_counts = {
        cell: load_mgf_spectrum_counts(configured_cells[cell].mgf_dir) for cell in PR_COMPARISON_CELLS
    }
    expected_pr_species = {cell: set(counts) for cell, counts in expected_pr_counts.items()}
    configured_models = load_models(CFG / "models.yaml")
    expected_pr_models = {
        cell: [name for name, model in configured_models.items() if model.applies_to(cell)]
        for cell in PR_COMPARISON_CELLS
    }
    frames = load_cell_pr_curves(
        root,
        PR_COMPARISON_CELLS,
        settings=replace(_PR_CURVE_SETTINGS, workers=workers),
        requirements=PrCurveRequirements(
            expected_species=expected_pr_species,
            require_complete=True,
            expected_models=expected_pr_models,
            expected_counts=expected_pr_counts,
        ),
    )
    if any(frames.values()):
        catalog_tasks.append(
            (
                plot_precision_coverage_panel,
                (frames,),
                output_dir,
                {
                    "filename": "precision_coverage_by_leakage",
                    "slug": "precision-coverage",
                    "title": "Peptide mass precision\N{EN DASH}coverage by reference filtering",
                    "question": "How does peptide mass precision change as each model predicts a larger share of test spectra?",
                    "takeaway": "Coverage separates confidence ranking from attainable recall across source and "
                    "reference-filtered datasets; filtering does not certify checkpoint training independence.",
                    "interpretation": "Coverage is the number of scored predictions retained at a threshold divided by "
                    "every spectrum in the panel's MGF files. Peptide mass precision is the mass-matched retained predictions "
                    "divided by all retained predictions. Tied scores enter together. Shading is a conditional "
                    "spectrum-resampling diagnostic with full replicate support, not peptide-level uncertainty.",
                    "caveat": "A curve ending below 100% means the completed model export lacks a non-NaN ranking score "
                    "for some spectra. Nine-species v2 uses its balanced source cell because no v2 cell is named "
                    "leaked. RNoVA uses summed native token Q-scores, not native target-decoy calibration.",
                    "alt": "Peptide mass precision-coverage panels pairing source and reference-filtered datasets, one "
                    "stack per dataset version, with shared zero-to-one axes.",
                    "section": "main",
                    "dataset": None,
                    "species": None,
                    "metric": None,
                    "variant": "precision-coverage",
                },
            )
        )
        catalog_tasks.append(
            (
                plot_precision_recall_panel,
                (frames,),
                output_dir,
                {
                    "filename": "precision_recall_by_leakage",
                    "slug": "precision-recall",
                    "title": "Mass precision\N{EN DASH}recall by reference filtering",
                    "question": "How do source and reference-filtered confidence trade-offs compare across dataset versions?",
                    "takeaway": "Paired rows expose the effect of reference-corpus exclusion on attainable mass recall and "
                    "confidence ordering; they do not establish independence from a checkpoint's unknown training lineage.",
                    "interpretation": "Recall counts every spectrum in each panel's MGF files, including spectra for which a model "
                    "declines to predict. Curves use measured confidence thresholds; tied scores enter together. "
                    "The added zero-recall, 100%-precision origin represents accepting no predictions. Shading is a "
                    "conditional spectrum-resampling diagnostic, not peptide-level uncertainty.",
                    "caveat": "Every plotted export is atomic, marked observed, and bounded by exact per-species MGF spectrum "
                    "counts. Nine-species v2 uses its balanced source cell because no v2 cell is named leaked. RNoVA "
                    "uses summed native token Q-scores, not native target-decoy calibration.",
                    "alt": "Mass precision-recall panels pairing source and reference-filtered datasets, one stack per "
                    "dataset version, with shared percentage axes and one model legend.",
                    "section": "main",
                    "dataset": None,
                    "species": None,
                    "metric": None,
                    "variant": "precision-recall",
                },
            )
        )
    else:
        logger.warning("no paired per-PSM exports found; omitting the precision curve figures")

    catalog_tasks.append(
        (
            plot_availability_matrix,
            (_SharedRef("table"),),
            output_dir,
            {
                "filename": "result_availability",
                "slug": "result-availability",
                "title": "Benchmark result availability",
                "question": "Which model and dataset combinations are fully scored, partial, absent, or not applicable?",
                "takeaway": "Coverage is reported as data in its own right, separate from model performance.",
                "interpretation": "Complete, partial, absent, and structurally unavailable cells use a categorical key.",
                "caveat": "A partial cell is labeled n/N; it is not silently treated as a complete benchmark result.",
                "alt": "Categorical matrix of peptide-recall result availability by model and benchmark dataset.",
                "section": "supplement",
                "dataset": None,
                "species": None,
                "metric": "pep_recall",
                "variant": "result-availability",
            },
        )
    )
    catalog_tasks.append(
        (
            partial(plot_availability_matrix, metric="fdr_recall"),
            (_SharedRef("table"),),
            output_dir,
            {
                "filename": "fdr_result_availability",
                "slug": "fdr-result-availability",
                "title": "Recall-at-FDR availability",
                "question": "Where can confidence-ranked recall at FDR be compared without inventing a confidence score?",
                "takeaway": "Recall at FDR is substantially less complete than peptide recall, so its evidence base "
                "is reported explicitly instead of being folded into a universal model ranking.",
                "interpretation": "The categorical matrix separates missing exports, partial species coverage, complete results, "
                "and non-applicable model/dataset pairs.",
                "caveat": "RNoVA retains native target-decoy filtering for internal discovery, but final peptide FDR "
                "is not evaluated for the shared benchmark; its exclusion is policy, not missing output.",
                "alt": "Categorical matrix of recall-at-FDR result availability by model and benchmark dataset.",
                "section": "supplement",
                "dataset": None,
                "species": None,
                "metric": "fdr_recall",
                "variant": "fdr-result-availability",
            },
        )
    )
    records.extend(_run_panel_tasks(catalog_tasks, workers))

    if supplementary_dir is not None:
        discovered = discover_supplementary_records(supplementary_dir)
        logger.info(f"discovered {len(discovered)} complete supplementary figure bundles")
        records.extend(discovered)
    return records


def _asset_href(path: Path, report_dir: Path) -> str:
    """Return a report-relative path for a figure asset."""
    return Path(os.path.relpath(path.resolve(), start=report_dir.resolve())).as_posix()


def _asset_file_uri(path: Path) -> str:
    """Return the canonical file URI used after a relative image fails."""
    return path.resolve().as_uri()


def _display_name(value: str) -> str:
    """Turn an internal benchmark key into concise report copy."""
    labels = {
        "five_deleaked": "Four test species · deleaked",
        "five_leaked": "Four test species · leaked control",
        "nine_species": "Nine species · leaked control",
    }
    return labels.get(value, value.replace("_", " ").title())


def _anchor(value: str) -> str:
    """Return a deterministic HTML-safe anchor fragment."""
    anchor = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return anchor or "unnamed"


def _models_for(table: pd.DataFrame, intervals: pd.DataFrame) -> list[str]:
    models: set[str] = set()
    for frame in (table, intervals):
        if "model" in frame:
            models.update(frame["model"].dropna().astype(str))
    return ordered_models(models)


def _published_interval_rows(intervals: pd.DataFrame) -> pd.DataFrame:
    if intervals.empty or not {"model", "metric"}.issubset(intervals):
        return intervals
    keep = [
        metric != "fdr_recall" or publishes_fdr(model_name=str(model))
        for model, metric in intervals[["model", "metric"]].itertuples(index=False, name=None)
    ]
    return intervals.loc[keep]


def _metric_status_html(rows: pd.DataFrame, metric: str) -> str:
    if rows.empty:
        return '<span class="state missing">No result</span>'
    status_column = f"status_{metric}"
    if status_column in rows:
        statuses = rows[status_column].dropna().astype(str)
        if not statuses.empty and statuses.eq("not_evaluated").all():
            return '<span class="state not-evaluated">Not evaluated by policy</span>'
        if not statuses.empty and statuses.eq("not_applicable").all():
            return '<span class="state not-applicable">Not applicable</span>'
        if statuses.eq("observed").any():
            return '<span class="state unavailable">CI unavailable</span>'
    elif metric in rows and rows[metric].notna().any():
        return '<span class="state unavailable">CI unavailable</span>'
    return '<span class="state missing">No result</span>'


def _interval_html(row: object, *, include_coverage: bool) -> str:
    if np.isfinite((row.ci_low, row.ci_high)).all():
        value = f"{float(row.point):.3f} [{float(row.ci_low):.3f}, {float(row.ci_high):.3f}]"
    else:
        value = f"{float(row.point):.3f} (CI unavailable)"
    coverage = ""
    if include_coverage and int(row.n_observed) < int(row.n_expected):
        coverage = f' <small class="coverage">{int(row.n_observed)}/{int(row.n_expected)} partial</small>'
    return f'<span class="uncertainty">{value}</span>{coverage}'


def _results_table_html(table: pd.DataFrame, aggregate_intervals: pd.DataFrame, cell: str) -> str:
    """Render aggregate point estimates, confidence intervals, and coverage."""
    aggregate_intervals = _published_interval_rows(aggregate_intervals)
    table_rows = table[table["dataset"].eq(cell)] if "dataset" in table else table.iloc[0:0]
    interval_rows = (
        aggregate_intervals[aggregate_intervals["dataset"].eq(cell)]
        if {"dataset", "model", "metric"}.issubset(aggregate_intervals)
        else pd.DataFrame(columns=("model", "metric"))
    )
    heading = "".join(f'<th scope="col">{html.escape(label)}</th>' for label in METRIC_LABELS.values())
    rows = []
    for model in _models_for(table_rows, interval_rows):
        model_table = table_rows[table_rows["model"].eq(model)]
        model_intervals = interval_rows[interval_rows["model"].eq(model)]
        metric_cells = []
        for metric in METRICS:
            interval = model_intervals[model_intervals["metric"].eq(metric)]
            content = (
                _interval_html(interval.iloc[0], include_coverage=True)
                if not interval.empty
                else _metric_status_html(model_table, metric)
            )
            metric_cells.append(f"<td>{content}</td>")
        row_class = ' class="alpha"' if model == ALPHANOVO else ""
        rows.append(f'<tr{row_class}><th scope="row">{html.escape(model)}</th>{"".join(metric_cells)}</tr>')
    body = "".join(rows) or '<tr><td colspan="6"><span class="state missing">No result rows</span></td></tr>'
    return (
        '<div class="table-wrap"><table class="result-table"><caption>'
        f"Dataset aggregate confidence intervals for {html.escape(_display_name(cell))}"
        '</caption><thead><tr><th scope="col">Model</th>'
        f"{heading}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _species_table_html(
    table: pd.DataFrame,
    direct_intervals: pd.DataFrame,
    cell: str,
    species: str,
) -> str:
    """Render direct species point estimates and confidence intervals."""
    direct_intervals = _published_interval_rows(direct_intervals)
    table_rows = (
        table[table["dataset"].eq(cell) & table["species"].eq(species)]
        if {"dataset", "species"}.issubset(table)
        else table.iloc[0:0]
    )
    interval_rows = (
        direct_intervals[direct_intervals["dataset"].eq(cell) & direct_intervals["species"].eq(species)]
        if {"dataset", "species", "model", "metric"}.issubset(direct_intervals)
        else pd.DataFrame(columns=("model", "metric"))
    )
    heading = "".join(f'<th scope="col">{html.escape(label)}</th>' for label in METRIC_LABELS.values())
    rows = []
    for model in _models_for(table_rows, interval_rows):
        model_table = table_rows[table_rows["model"].eq(model)]
        model_intervals = interval_rows[interval_rows["model"].eq(model)]
        metric_cells = []
        for metric in METRICS:
            interval = model_intervals[model_intervals["metric"].eq(metric)]
            content = (
                _interval_html(interval.iloc[0], include_coverage=False)
                if not interval.empty
                else _metric_status_html(model_table, metric)
            )
            metric_cells.append(f"<td>{content}</td>")
        row_class = ' class="alpha"' if model == ALPHANOVO else ""
        rows.append(f'<tr{row_class}><th scope="row">{html.escape(model)}</th>{"".join(metric_cells)}</tr>')
    body = "".join(rows) or '<tr><td colspan="6"><span class="state missing">No result rows</span></td></tr>'
    return (
        '<div class="table-wrap"><table class="result-table species-result-table"><caption>'
        f"Direct confidence intervals for {html.escape(_display_name(species))}"
        '</caption><thead><tr><th scope="col">Model</th>'
        f"{heading}</tr></thead><tbody>{body}</tbody></table></div>"
    )


_PR_STATUS_LABELS = {
    "observed": "Observed",
    "missing_export": "Missing Export",
    "missing_species": "Missing Species",
    "unsweepable": "Unsweepable",
    "insufficient_variation": "Insufficient Variation",
    "not_evaluated": "Not Evaluated",
}


def _pr_availability_html(pr_availability: pd.DataFrame, datasets: Sequence[str]) -> str:
    """Render species-aware PR statuses as a model-by-dataset matrix."""
    if pr_availability.empty or not {"dataset", "model", "status"}.issubset(pr_availability):
        return '<p class="section-note">No precision-recall availability records were supplied.</p>'
    models = ordered_models(pr_availability["model"].dropna().astype(str))
    heading = "".join(f'<th scope="col">{html.escape(_display_name(dataset))}</th>' for dataset in datasets)
    rows = []
    status_order = [*_PR_STATUS_LABELS, *sorted(set(pr_availability["status"]) - set(_PR_STATUS_LABELS))]
    for model in models:
        cells = []
        for dataset in datasets:
            subset = pr_availability[pr_availability["model"].eq(model) & pr_availability["dataset"].eq(dataset)]
            if subset.empty:
                content = '<span class="state missing">No availability record</span>'
            else:
                parts = []
                total = len(subset)
                for status in status_order:
                    status_rows = subset[subset["status"].eq(status)]
                    if status_rows.empty:
                        continue
                    label = _PR_STATUS_LABELS.get(str(status), _display_name(str(status)))
                    details = (
                        "; ".join(dict.fromkeys(status_rows["detail"].dropna().astype(str)))
                        if "detail" in status_rows
                        else ""
                    )
                    detail_html = f"<small>{html.escape(details)}</small>" if details else ""
                    parts.append(
                        f'<span class="pr-status status-{_anchor(str(status))}">'
                        f"{html.escape(label)} {len(status_rows)}/{total}{detail_html}</span>"
                    )
                content = "".join(parts)
            cells.append(f"<td>{content}</td>")
        row_class = ' class="alpha"' if model == ALPHANOVO else ""
        rows.append(f'<tr{row_class}><th scope="row">{html.escape(model)}</th>{"".join(cells)}</tr>')
    return (
        '<div class="table-wrap"><table class="availability-matrix"><caption>'
        "Explicit per-species precision-recall export states"
        '</caption><thead><tr><th scope="col">Model</th>'
        f"{heading}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _appendix_value(value: object, column: str) -> str:
    if pd.isna(value):
        return "Missing"
    if column in {"point", "point_backbone_balanced", "bootstrap_mean", "bootstrap_std", "ci_low", "ci_high"}:
        return f"{float(value):.3f}"
    if column in {"n_spectra", "n_backbones", "num_replicates", "seed"}:
        return f"{int(value):,}"
    return html.escape(str(value))


def _source_contains_unpublished_fdr(csv_path: Path) -> bool:
    if not csv_path.exists():
        return False
    try:
        identities = pd.read_csv(csv_path, usecols=["model", "metric"])
    except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError):
        return True
    return any(
        metric == "fdr_recall" and not publishes_fdr(model_name=str(model))
        for model, metric in identities[["model", "metric"]].itertuples(index=False, name=None)
    )


def _withheld_source_notice() -> str:
    return '<span class="state not-evaluated">Source withheld: regenerate under the current publication policy</span>'


def _bootstrap_appendix_html(
    direct_intervals: pd.DataFrame,
    summary_path: Path | None,
    bundle_prefixes: Sequence[Path],
) -> str:
    """Render validated direct rows and links to policy-safe sources."""
    direct_intervals = _published_interval_rows(direct_intervals)
    columns = (
        "dataset",
        "species",
        "model",
        "metric",
        "point",
        "point_backbone_balanced",
        "estimand",
        "bootstrap_mean",
        "bootstrap_std",
        "ci_low",
        "ci_high",
        "interval_status",
        "resampling_unit",
        "n_spectra",
        "n_backbones",
        "num_replicates",
        "seed",
    )
    headings = "".join(f'<th scope="col">{html.escape(column.replace("_", " ").title())}</th>' for column in columns)
    present_sort = [column for column in ("dataset", "species", "model", "metric") if column in direct_intervals]
    ordered = (
        direct_intervals.sort_values(present_sort, kind="stable")
        if present_sort and not direct_intervals.empty
        else direct_intervals
    )
    rows = []
    for values in ordered.reindex(columns=columns).itertuples(index=False, name=None):
        cells = "".join(
            f"<td>{_appendix_value(value, column)}</td>" for column, value in zip(columns, values, strict=True)
        )
        rows.append(f'<tr class="bootstrap-row">{cells}</tr>')
    body = "".join(rows) or (
        f'<tr><td colspan="{len(columns)}"><span class="state missing">No bootstrap rows supplied</span></td></tr>'
    )
    if summary_path is None:
        summary_link = '<span class="state missing">Consolidated summary CSV not supplied</span>'
    elif _source_contains_unpublished_fdr(summary_path):
        summary_link = _withheld_source_notice()
    else:
        summary_href = summary_path.resolve().as_posix()
        summary_link = f'<a href="{html.escape(summary_href)}"><code>{html.escape(summary_href)}</code></a>'
    bundle_links = []
    for supplied_prefix in bundle_prefixes:
        prefix = Path(supplied_prefix).with_suffix("")
        if _source_contains_unpublished_fdr(prefix.with_suffix(".csv")):
            bundle_links.append(
                f'<li class="bundle-source"><span>{html.escape(prefix.name)}</span>{_withheld_source_notice()}</li>'
            )
            continue
        assets = []
        for suffix in (".csv", ".npz", ".json"):
            asset = prefix.with_suffix(suffix).resolve().as_posix()
            assets.append(f'<a href="{html.escape(asset)}"><code>{html.escape(asset)}</code></a>')
        bundle_links.append(f'<li class="bundle-source"><span>{html.escape(prefix.name)}</span>{"".join(assets)}</li>')
    sources = "".join(bundle_links) or '<li><span class="state missing">No group bundles supplied</span></li>'
    return (
        '<div class="bootstrap-sources"><p><strong>Consolidated summary CSV</strong> '
        f"{summary_link}</p><ol>{sources}</ol></div>"
        '<div class="table-wrap appendix-wrap"><table class="bootstrap-table"><caption>'
        f"All {len(direct_intervals):,} validated direct bootstrap interval rows"
        f"</caption><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _figure_html(record: FigureRecord, index: int, report_dir: Path) -> str:
    """Render one gallery figure with linked lazy PNG and all static assets."""
    png = _asset_href(record.paths["png"], report_dir)
    png_file_uri = _asset_file_uri(record.paths["png"])
    assets = "".join(
        f'<a href="{html.escape(path)}"><code>{html.escape(path)}</code></a>'
        for suffix in FIGURE_FORMATS
        if suffix in record.paths
        for path in (_asset_href(record.paths[suffix], report_dir),)
    )
    return f"""
    <article class="evidence" id="{html.escape(record.slug)}">
      <header class="evidence-head">
        <span class="figure-number">Figure {index}</span>
        <h3>{html.escape(record.title)}</h3>
        <p class="question">{html.escape(record.question)}</p>
      </header>
      <p class="takeaway"><span>Recorded result</span>{html.escape(record.takeaway)}</p>
      <figure>
        <a class="preview-link" href="{html.escape(png)}"><img loading="lazy" src="{html.escape(png)}" data-file-src="{html.escape(png_file_uri)}" alt="{html.escape(record.alt)}"></a>
        <figcaption>
          <span>{html.escape(record.interpretation)}</span>
          <span class="asset-links"><span>Figure files</span>{assets}</span>
        </figcaption>
      </figure>
      <p class="caveat"><span>Coverage note</span>{html.escape(record.caveat)}</p>
    </article>"""


def _variant_figures_html(
    records: Sequence[FigureRecord],
    figure_indices: Mapping[int, int],
    report_dir: Path,
) -> str:
    """Render records grouped by stable hierarchy variant."""
    if not records:
        return '<p class="section-note">No figures are assigned to this hierarchy node.</p>'
    groups = []
    variants = dict.fromkeys(record.variant for record in records)
    for variant in variants:
        variant_records = [record for record in records if record.variant == variant]
        figures_html = "".join(
            _figure_html(record, figure_indices[id(record)], report_dir) for record in variant_records
        )
        groups.append(
            '<section class="variant-group">'
            f"<h4>{html.escape(_display_name(variant))}</h4>"
            f'<div class="figure-catalog">{figures_html}</div></section>'
        )
    return "".join(groups)


def _toc_figure_links(records: Sequence[FigureRecord], level: int) -> str:
    return "".join(
        f'<li class="toc-level-{level} minor"><a href="#{html.escape(record.slug)}">'
        f"{html.escape(record.title)}</a></li>"
        for record in records
    )


def _resolve_figure_traversal(
    figures: Sequence[FigureRecord],
    datasets: Sequence[str],
    species_by_dataset: Mapping[str, Sequence[str]],
) -> tuple[dict[tuple[str | None, str | None], list[FigureRecord]], dict[int, int]]:
    """Resolve hierarchy membership and figure indices in display order."""
    node_order = [
        node
        for dataset in datasets
        for node in [(dataset, None), *((dataset, species) for species in species_by_dataset[dataset])]
    ]
    node_order.append((None, None))
    records_by_node: dict[tuple[str | None, str | None], list[FigureRecord]] = {node: [] for node in node_order}
    for record in figures:
        node = (record.dataset, record.species if record.dataset is not None else None)
        records_by_node[node].append(record)
    for node_records in records_by_node.values():
        node_records.sort(key=lambda record: (record.variant, record.slug))
    display_records = [record for node in node_order for record in records_by_node[node]]
    figure_indices = {id(record): index for index, record in enumerate(display_records, start=1)}
    return records_by_node, figure_indices


def render_html(  # noqa: PLR0913 - validated gallery inputs remain independently consumable
    table: pd.DataFrame,
    runtag: str,
    root: Path,
    figures: Sequence[FigureRecord],
    report_path: Path | None = None,
    *,
    direct_intervals: pd.DataFrame | None = None,
    aggregate_intervals: pd.DataFrame | None = None,
    pr_availability: pd.DataFrame | None = None,
    dataset_species: Mapping[str, Sequence[str]] | None = None,
    bootstrap_summary_path: Path | None = None,
    bootstrap_prefixes: Sequence[Path] | None = None,
) -> str:
    """Render an exhaustive dataset-to-species engineering gallery."""
    direct = _published_interval_rows(direct_intervals if direct_intervals is not None else pd.DataFrame())
    aggregates = _published_interval_rows(aggregate_intervals if aggregate_intervals is not None else pd.DataFrame())
    availability = pr_availability if pr_availability is not None else pd.DataFrame()
    species_mapping = dataset_species or {}
    prefixes = bootstrap_prefixes or ()
    report_dir = report_path.parent if report_path is not None else Path.cwd()
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    configured_datasets = list(dict.fromkeys(str(dataset) for dataset in species_mapping))
    dataset_values: set[str] = set(configured_datasets)
    for frame in (table, direct, aggregates, availability):
        if "dataset" in frame:
            dataset_values.update(frame["dataset"].dropna().astype(str))
    dataset_values.update(str(record.dataset) for record in figures if record.dataset is not None)
    datasets = [*configured_datasets, *sorted(dataset_values.difference(configured_datasets))]

    species_by_dataset: dict[str, list[str]] = {}
    for dataset in datasets:
        configured = [str(species) for species in species_mapping.get(dataset, ())]
        extras: set[str] = set()
        for frame in (table, direct, availability):
            if {"dataset", "species"}.issubset(frame):
                extras.update(frame.loc[frame["dataset"].eq(dataset), "species"].dropna().astype(str))
        extras.update(
            str(record.species) for record in figures if record.dataset == dataset and record.species is not None
        )
        species_by_dataset[dataset] = [*dict.fromkeys(configured), *sorted(extras.difference(configured))]

    records_by_node, figure_indices = _resolve_figure_traversal(figures, datasets, species_by_dataset)
    legacy_records = records_by_node[None, None]
    toc_items = ['<li class="toc-level-0"><a href="#overview">Overview</a></li>']
    dataset_sections = []
    for dataset in datasets:
        dataset_anchor = f"dataset-{_anchor(dataset)}"
        dataset_records = records_by_node[dataset, None]
        toc_items.append(
            f'<li class="toc-level-0"><a href="#{dataset_anchor}">{html.escape(_display_name(dataset))}</a></li>'
        )
        toc_items.append(_toc_figure_links(dataset_records, 1))
        species_sections = []
        for species in species_by_dataset[dataset]:
            species_anchor = f"{dataset_anchor}-species-{_anchor(species)}"
            species_records = records_by_node[dataset, species]
            toc_items.append(
                f'<li class="toc-level-1"><a href="#{species_anchor}">{html.escape(_display_name(species))}</a></li>'
            )
            toc_items.append(_toc_figure_links(species_records, 2))
            species_sections.append(
                f'<section class="species-section" id="{species_anchor}">'
                f'<div class="section-kicker">Species · {html.escape(dataset)}</div>'
                f"<h3>{html.escape(_display_name(species))}</h3>"
                f"{_species_table_html(table, direct, dataset, species)}"
                f"{_variant_figures_html(species_records, figure_indices, report_dir)}</section>"
            )
        dataset_sections.append(
            f'<section class="block dataset-section" id="{dataset_anchor}">'
            '<div class="section-kicker">Dataset</div>'
            f"<h2>{html.escape(_display_name(dataset))}</h2>"
            '<p class="section-note">Dataset aggregate intervals use equal species weighting; '
            "partial coverage remains attached to each numeric cell.</p>"
            f"{_results_table_html(table, aggregates, dataset)}"
            f"{_variant_figures_html(dataset_records, figure_indices, report_dir)}"
            f"{''.join(species_sections)}</section>"
        )
    toc_items.extend(
        [
            '<li class="toc-level-0"><a href="#legacy">Legacy and migrated figures</a></li>',
            _toc_figure_links(legacy_records, 1),
            '<li class="toc-level-0"><a href="#bootstrap-appendix">Complete bootstrap appendix</a></li>',
            '<li class="toc-level-0"><a href="#provenance">Provenance</a></li>',
        ]
    )

    status_columns = [f"status_{metric}" for metric in METRICS if f"status_{metric}" in table]
    statuses = (
        pd.concat([table[column] for column in status_columns], ignore_index=True)
        if status_columns
        else pd.Series(dtype="object")
    )
    n_observed = int(statuses.eq("observed").sum())
    n_missing = int(statuses.eq("missing").sum())
    n_not_applicable = int(statuses.eq("not_applicable").sum())
    n_not_evaluated = int(statuses.eq("not_evaluated").sum())
    appendix_html = _bootstrap_appendix_html(direct, bootstrap_summary_path, prefixes)

    css = f"""
    :root{{--night:{NORD["bg"]};--card:{NORD["card"]};--line:{NORD["border"]};--text:{NORD["text"]};
      --head:{NORD["head"]};--frost:{NORD["accent"]};--good:{NORD["good"]};--warn:{NORD["warn"]};
      --bad:{NORD["bad"]};--paper:#ffffff}}
    *{{box-sizing:border-box}}
    html{{scroll-behavior:smooth}}
    body{{margin:0;background:var(--night);color:var(--text);font:15px/1.6 Inter,ui-sans-serif,system-ui,sans-serif}}
    a{{color:var(--frost);text-underline-offset:3px}}
    .shell{{display:grid;grid-template-columns:280px minmax(0,1fr);min-height:100vh}}
    nav{{position:sticky;top:0;height:100vh;padding:30px 24px;border-right:1px solid var(--line);overflow:auto}}
    .mark{{display:flex;align-items:center;gap:10px;color:var(--head);font-weight:750;letter-spacing:.04em}}
    .mark::before{{content:"\N{GREEK SMALL LETTER ALPHA}";display:grid;place-items:center;width:34px;height:34px;border-radius:50%;background:var(--frost);color:var(--night);font:700 20px/1 serif}}
    nav .run{{margin:18px 0 26px;color:var(--frost);font:600 11px/1.5 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.12em}}
    nav ol{{list-style:none;padding:0;margin:0}}
    nav li{{margin:7px 0}}
    nav li.toc-level-1{{padding-left:14px;border-left:1px solid var(--line);font-size:13px}}
    nav li.toc-level-2{{padding-left:28px;border-left:1px solid var(--line);font-size:12px}}
    nav li.minor{{color:#b8c0ce}}
    nav a{{color:inherit;text-decoration:none}}nav a:hover{{color:var(--frost)}}
    main{{width:min(1320px,100%);padding:52px clamp(24px,5vw,72px) 90px}}
    .eyebrow,.section-kicker{{color:var(--frost);font:700 11px/1.4 ui-monospace,monospace;letter-spacing:.14em;text-transform:uppercase}}
    h1{{max-width:900px;margin:16px 0 18px;color:var(--head);font:760 clamp(38px,6vw,70px)/.98 Georgia,serif;letter-spacing:-.035em}}
    h2{{margin:0 0 24px;color:var(--head);font:700 29px/1.15 Georgia,serif}}
    h3{{color:var(--head)}}h4{{margin:24px 0 12px;color:var(--frost);font-size:14px}}
    .dek{{max-width:860px;margin:0;color:#b8c0ce;font-size:18px}}
    .measure{{display:flex;gap:2px;height:7px;margin:38px 0 56px}}
    .measure span{{display:block;background:var(--frost)}}.measure span:nth-child(1){{width:58%}}
    .measure span:nth-child(2){{width:27%;background:var(--good)}}.measure span:nth-child(3){{width:15%;background:var(--warn)}}
    section.block{{margin:0 0 76px;scroll-margin-top:25px}}
    .section-kicker{{margin-bottom:8px}}.section-note{{max-width:860px;margin:-10px 0 24px;color:#b8c0ce}}
    .status-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:22px}}
    .status-card{{padding:22px;background:var(--card);border:1px solid var(--line);border-radius:3px}}
    .status-card strong{{display:block;color:var(--head);font:700 28px/1 Georgia,serif}}
    .status-card span{{display:block;margin-top:8px;color:#b8c0ce;font-size:12px}}
    .key{{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:26px;padding:14px 16px;border:1px solid var(--line)}}
    .key b{{color:var(--head)}}.derivation{{margin:18px 0;padding:20px 22px;background:var(--card);border-left:3px solid var(--warn)}}
    .derivation h3{{margin:0 0 10px}}.derivation p{{margin:7px 0;color:#c4cbd6;font-size:13px}}
    .dataset-section{{padding-top:8px;border-top:2px solid var(--frost)}}
    .species-section{{margin:48px 0 0;padding:32px 0 0;border-top:1px solid var(--line);scroll-margin-top:25px}}
    .species-section>h3{{margin:8px 0 20px;font:700 24px/1.15 Georgia,serif}}
    .variant-group{{margin-top:26px}}
    .evidence{{margin:0 0 30px;padding:clamp(20px,4vw,36px);background:var(--card);border:1px solid var(--line);border-radius:4px;scroll-margin-top:25px}}
    .evidence-head{{display:grid;grid-template-columns:125px 1fr;gap:2px 20px;margin-bottom:18px}}
    .figure-number{{grid-row:1/3;color:var(--frost);font:700 11px/1.4 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.12em}}
    .evidence h3{{margin:0;font:700 24px/1.15 Georgia,serif}}.question{{margin:7px 0 0;color:#b8c0ce;font-style:italic}}
    .takeaway,.caveat{{display:grid;grid-template-columns:125px 1fr;gap:20px;margin:16px 0;padding:14px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}}
    .takeaway span,.caveat span{{color:var(--frost);font:700 10px/1.5 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.1em}}
    figure{{margin:22px 0 0}}.preview-link{{display:block}}
    figure img{{display:block;width:100%;height:auto;background:var(--paper);border:1px solid #c8cbd1}}
    figcaption{{display:grid;gap:10px;margin-top:12px;color:#b8c0ce;font-size:12px}}
    .asset-links{{display:grid;gap:3px}}.asset-links>span{{color:var(--frost);font-weight:700;text-transform:uppercase}}
    .asset-links a{{width:fit-content;max-width:100%}}code{{white-space:normal;overflow-wrap:anywhere}}
    .table-wrap{{max-width:100%;overflow-x:auto;margin:16px 0 26px;padding:0 18px 18px;background:var(--card);border:1px solid var(--line)}}
    table{{width:100%;border-collapse:collapse;font-size:12px}}caption{{padding:10px 0;text-align:left;color:#b8c0ce}}
    th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top;white-space:nowrap}}
    th:first-child{{position:sticky;left:0;background:var(--card);text-align:left}}thead th{{color:var(--frost)}}tbody th{{color:var(--head)}}
    tr.alpha{{background:rgba(136,192,208,.12)}}.uncertainty{{font-variant-numeric:tabular-nums}}
    .coverage{{display:block;color:var(--warn)}}.state{{font-weight:650}}.missing{{color:var(--bad)}}
    .not-applicable{{color:#b8c0ce}}.not-evaluated,.unavailable{{color:var(--warn)}}
    .pr-status{{display:block;text-align:left}}.pr-status small{{display:block;color:#b8c0ce;white-space:normal}}
    .bootstrap-sources{{padding:20px;background:var(--card);border-left:3px solid var(--frost)}}
    .bootstrap-sources ol{{columns:2;column-gap:30px}}.bundle-source{{break-inside:avoid;margin-bottom:12px}}
    .bundle-source span,.bundle-source a{{display:block}}.appendix-wrap{{max-height:72vh}}
    .bootstrap-table thead{{position:sticky;top:0;background:var(--card)}}.provenance{{padding:22px;background:var(--card);border-left:3px solid var(--frost)}}
    @media(max-width:850px){{.shell{{display:block}}nav{{position:relative;height:auto;border-right:0;border-bottom:1px solid var(--line)}}nav ol{{columns:2}}main{{padding-top:34px}}.status-grid{{grid-template-columns:1fr}}.bootstrap-sources ol{{columns:1}}}}
    @media(max-width:600px){{.evidence-head,.takeaway,.caveat{{grid-template-columns:1fr}}.figure-number{{grid-row:auto}}nav ol{{columns:2}}nav li.minor{{display:none}}}}
    """
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AlphaNovo exhaustive benchmark gallery · {html.escape(runtag)}</title>
  <style>{css}</style>
  <script type="text/javascript">
document.addEventListener("error", (event) => {{
  const image = event.target;
  if (!(image instanceof HTMLImageElement)) return;
  const fallback = image.dataset.fileSrc;
  if (!fallback || image.src === fallback) return;
  image.src = fallback;
}}, true);
  </script>
</head>
<body>
<div class="shell">
  <nav aria-label="Report contents">
    <div class="mark">AlphaNovo</div>
    <div class="run">Engineering gallery<br>run {html.escape(runtag)}</div>
    <ol>{"".join(toc_items)}</ol>
  </nav>
  <main>
    <header>
      <div class="eyebrow">De novo peptide sequencing · complete benchmark evidence</div>
      <h1>Exhaustive benchmark engineering gallery</h1>
      <p class="dek">This exhaustive engineering gallery organizes every exported figure and uncertainty row by dataset and species. Leaked controls are first-class diagnostic cells in the same hierarchy, never hidden or relegated by editorial priority.</p>
      <div class="measure" aria-hidden="true"><span></span><span></span><span></span></div>
    </header>

    <section class="block" id="overview">
      <div class="section-kicker">Overview</div>
      <h2>Coverage and precision-recall availability</h2>
      <div class="status-grid">
        <div class="status-card"><strong>{n_observed:,}</strong><span>Observed metric values</span></div>
        <div class="status-card"><strong>{n_missing:,}</strong><span>No-result metric entries</span></div>
        <div class="status-card"><strong>{n_not_evaluated:,}</strong><span>Not-evaluated metric entries</span></div>
        <div class="status-card"><strong>{n_not_applicable:,}</strong><span>Not-applicable metric entries</span></div>
      </div>
      <div class="key"><span><b>No result</b> export or metric absent</span><span><b>Not evaluated by policy</b> deliberately excluded metric</span><span><b>Not applicable</b> structurally unavailable</span><span><b>n/N partial</b> incomplete species coverage</span></div>
      <h3>Precision-recall availability</h3>
      {_pr_availability_html(availability, datasets)}
    </section>

    {"".join(dataset_sections)}

    <section class="block" id="legacy">
      <div class="section-kicker">Legacy</div>
      <h2>Legacy and migrated figures</h2>
      <p class="section-note">Figures without dataset-species hierarchy metadata remain available here exactly once.</p>
      {_variant_figures_html(legacy_records, figure_indices, report_dir)}
    </section>

    <section class="block" id="bootstrap-appendix">
      <div class="section-kicker">Numerical evidence</div>
      <h2>Complete bootstrap appendix</h2>
      <p class="section-note">Every validated direct species interval is listed; no rows are sampled or curated away.</p>
      {appendix_html}
    </section>

    <section class="block" id="provenance">
      <div class="section-kicker">Provenance</div>
      <h2>Provenance</h2>
      <div class="provenance">Generated {generated}. Benchmark root: <code>{html.escape(str(root))}</code>. Figure previews link to PNG assets and retain report-relative PDF and PNG source links. Missing, not-applicable, partial, and unsweepable states remain explicit; no unavailable value is replaced with a number.</div>
    </section>
  </main>
</div>
</body>
</html>"""


def discover_bootstrap_prefixes(
    bootstrap_root: Path,
    expected_groups: Mapping[str, Sequence[str]],
) -> list[Path]:
    """Discover bootstrap bundle prefixes with exact configured group coverage."""
    expected = {
        (str(dataset), str(species)) for dataset, species_names in expected_groups.items() for species in species_names
    }
    discovered = {
        (metadata_path.parent.parent.name, metadata_path.parent.name)
        for metadata_path in bootstrap_root.glob("*/*/bootstrap.json")
    }
    missing = sorted(expected - discovered)
    unexpected = sorted(discovered - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing=" + ",".join(f"{dataset}/{species}" for dataset, species in missing))
        if unexpected:
            details.append("unexpected=" + ",".join(f"{dataset}/{species}" for dataset, species in unexpected))
        raise ValueError("bootstrap group coverage does not match configuration: " + "; ".join(details))
    return [bootstrap_root / dataset / species / "bootstrap" for dataset, species in sorted(discovered)]


def _resolve_regime_root(pooled_regime_root: Path | None, bootstrap_root: Path | None) -> Path | None:
    """Return the pooled-regime root, derived from the spectrum-bundle root when unset.

    Returns ``None`` when bundles were supplied as explicit prefixes and no
    pooled root was given; whether that is fatal is decided by the figure
    catalog, which needs pooled evidence only when the digest profile exists.
    """
    if pooled_regime_root is not None:
        return pooled_regime_root
    return bootstrap_root.parent / "regime" if bootstrap_root is not None else None


def load_pooled_regime_evidence(regime_root: Path, dataset: str, regimes: Sequence[str]) -> pd.DataFrame:
    """Load and validate the spectrum-pooled digest-regime bootstrap bundles.

    Parameters
    ----------
    regime_root : pathlib.Path
        Root containing ``dataset/regime/bootstrap`` pooled bundles.
    dataset : str
        Dataset cell whose pooled regimes are loaded.
    regimes : collections.abc.Sequence[str]
        Pooled regime keys that must all be present.

    Returns
    -------
    pandas.DataFrame
        Validated pooled summaries whose ``species`` field is the regime key.

    Raises
    ------
    FileNotFoundError
        If a required pooled bundle is absent.
    ValueError
        If the loaded bundles' ``species`` keys are not exactly ``regimes``.
        ``bootstrap_pooled_group`` writes its free-form ``--regime`` argument
        into that field, so a bundle built under a different spelling would
        otherwise load cleanly and then match no figure column.
    """
    prefixes = [regime_root / dataset / regime / "bootstrap" for regime in regimes]
    absent = [prefix for prefix in prefixes if not prefix.with_suffix(".json").exists()]
    if absent:
        raise FileNotFoundError(
            "missing pooled regime bootstrap bundles: " + ", ".join(str(prefix) for prefix in absent)
        )
    direct = _exclude_bootstrap_metrics(load_bootstrap_evidence(prefixes), ()).direct
    loaded = set(direct["species"])
    if loaded != set(regimes):
        raise ValueError(
            f"pooled regime bundles under {regime_root / dataset} carry regime keys {sorted(loaded)}, "
            f"but the report looks them up as {sorted(set(regimes))}"
        )
    return direct


def main(  # noqa: PLR0913 - CLI paths remain explicit
    runtag: str = DEFAULT_RUNTAG,
    out: Path = Path("docs/benchmark_report.html"),
    figure_dir: Path = Path("outputs/benchmark_report/figures"),
    supplementary_dir: Path = Path("outputs/supplementary_figures"),
    bootstrap_summary: list[Path] | None = None,
    bootstrap_root: Path | None = None,
    pooled_regime_root: Path | None = None,
    bootstrap_summary_path: Path | None = None,
    exclude_bootstrap_metric: list[str] | None = None,
    workers: int = typer.Option(1, min=1, help="Independent panel and precision-curve worker processes."),
) -> None:
    """Build the benchmark HTML report and publication figure bundles.

    Parameters
    ----------
    runtag : str
        Suite run tag selecting the benchmark root.
    out : Path
        Output HTML path.
    figure_dir : Path
        Directory receiving PDF and PNG figure assets.
    supplementary_dir : Path
        Directory containing migrated real-data supplementary bundles.
    bootstrap_summary : list[Path], optional
        Bootstrap bundle prefixes loaded and validated once for the exhaustive gallery.
    bootstrap_root : pathlib.Path, optional
        Root containing ``dataset/species/bootstrap`` bundles. Exact configured
        dataset/species coverage is required.
    pooled_regime_root : pathlib.Path, optional
        Root containing ``dataset/regime/bootstrap`` spectrum-pooled bundles.
        Defaults to the ``regime`` directory beside ``bootstrap_root``.
    bootstrap_summary_path : pathlib.Path, optional
        Consolidated direct-interval CSV linked from the complete appendix.
    exclude_bootstrap_metric : list[str], optional
        Bootstrap metrics to omit from reconciliation, intervals, and gallery
        evidence. The current master-table point remains visible with its
        confidence interval marked unavailable.
    workers : int, default=1
        Independent processes used for precision curves and panel rendering.
    """
    if bootstrap_summary and bootstrap_root is not None:
        raise ValueError("supply either bootstrap_summary or bootstrap_root, not both")
    root = bench_root(runtag)
    table = build_table(root)
    prefixes = bootstrap_summary
    if bootstrap_summary or bootstrap_root is not None:
        configured_datasets = load_datasets(CFG / "datasets.yaml")
        dataset_species = {
            dataset: list(dict.fromkeys(table.loc[table["dataset"].eq(dataset), "species"].dropna().astype(str)))
            for dataset in configured_datasets
        }
        if bootstrap_root is not None:
            prefixes = discover_bootstrap_prefixes(bootstrap_root, dataset_species)
        assert prefixes is not None
        bootstrap_evidence = _exclude_bootstrap_metrics(
            load_bootstrap_evidence(prefixes),
            exclude_bootstrap_metric or (),
        )
        table = reconcile_direct_intervals(table, bootstrap_evidence.direct)
        aggregate_intervals = aggregate_dataset_intervals(
            bootstrap_evidence,
            dataset_species,
            macro_prefixes={dataset: root / "metrics/bootstrap" / f"{dataset}_macro" for dataset in dataset_species},
        )
        status_columns = [f"status_{metric}" for metric in METRICS if f"status_{metric}" in table]
        evaluated_rows = table.loc[
            table[status_columns].eq("observed").any(axis=1),
            ["model", "dataset"],
        ]
        evaluated_pairs = {(str(row.model), str(row.dataset)) for row in evaluated_rows.itertuples(index=False)}
        pr_catalog = load_species_pr_curves(
            root,
            dataset_species,
            list(load_models(CFG / "models.yaml")),
            settings=replace(_PR_CURVE_SETTINGS, workers=workers),
            requirements=PrCurveRequirements(evaluated_pairs=evaluated_pairs),
        )
        regime_root = _resolve_regime_root(pooled_regime_root, bootstrap_root)
        pooled_prefixes = [] if regime_root is None else [regime_root / "five_deleaked" / POOLED_REGIME / "bootstrap"]
        pooled_evidence = (
            None if regime_root is None else load_pooled_regime_evidence(regime_root, "five_deleaked", [POOLED_REGIME])
        )
    else:
        bootstrap_evidence = None
        dataset_species = None
        aggregate_intervals = None
        pr_catalog = None
        pooled_evidence = None
        pooled_prefixes = []
    figures = build_figure_catalog(
        table,
        root,
        figure_dir,
        supplementary_dir,
        bootstrap_evidence=bootstrap_evidence,
        aggregate_intervals=aggregate_intervals,
        dataset_species=dataset_species,
        pooled_evidence=pooled_evidence,
        workers=workers,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_html(
            table,
            runtag,
            root,
            figures,
            direct_intervals=bootstrap_evidence.direct if bootstrap_evidence is not None else None,
            aggregate_intervals=aggregate_intervals,
            pr_availability=pr_catalog.availability if pr_catalog is not None else None,
            dataset_species=dataset_species,
            bootstrap_summary_path=bootstrap_summary_path,
            bootstrap_prefixes=[*(prefixes or []), *pooled_prefixes],
            report_path=out,
        ),
        encoding="utf-8",
    )
    unavailable = int((~table["status_pep_recall"].eq("observed")).sum())
    typer.echo(
        f"{out}: {len(table)} rows, {unavailable} unavailable ({unavailable / len(table):.0%}), "
        f"{len(figures)} publication figures"
    )


if __name__ == "__main__":
    typer.run(main)
