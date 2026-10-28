"""Load scored benchmark tables and reconcile saved interval estimates."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from alphanovo.utils.benchmark_scores import HEADLINE_METRICS as METRICS
from experiments.benchmark.registry import CFG, ModelSpec, load_datasets, load_models
from experiments.benchmark.staging import normalize_species

# Earlier metric exports display four decimal places; bootstrap arrays retain source precision.
DIRECT_POINT_ATOL = 5.1e-5
MetricStatus = Literal["observed", "missing", "not_applicable"]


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


def metric_status(value: float, *, applicable: bool = True) -> MetricStatus:
    """Classify whether a benchmark metric is observed or unavailable.

    Parameters
    ----------
    value : float
        Observed value or a missing value.
    applicable : bool, optional
        Whether this checkpoint may be evaluated on the dataset cell.

    Returns
    -------
    MetricStatus
        ``"observed"`` when an applicable value is present,
        ``"not_applicable"`` for an invalid checkpoint/cell pair,
        ``"missing"`` otherwise.
    """
    if not applicable:
        return "not_applicable"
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
            metric_status(value, applicable=applicable)
            for value, applicable in table[[metric, "applicable"]].itertuples(index=False, name=None)
        ]
        table[f"status_{metric}"] = statuses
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


def load_digest_profile(root: Path, cell: str, *, path: Path | None = None) -> pd.DataFrame | None:
    """Read the selected per-species digest profile."""
    selected = Path(path) if path is not None else root / f"digest_profile_{cell}.csv"
    if not selected.is_file():
        if path is not None:
            raise FileNotFoundError(selected)
        return None
    frame = pd.read_csv(selected)
    frame["species"] = frame["species"].map(normalize_species)
    frame.attrs["source_path"] = selected
    return frame
