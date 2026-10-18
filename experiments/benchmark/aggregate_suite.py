"""Build the suite master table from provenance-attested scored metrics.

Normal mode reuses only CSVs whose sidecars match current scoring inputs and
atomically refreshes stale artifacts. Aggregation-only mode never invokes heavy
scoring and rejects missing or stale provenance.
"""

import re
from math import isfinite
from pathlib import Path

import h5py
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.data import result_artifacts_complete
from experiments.benchmark.aggregate import build_master_table, write_master
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import (
    _prediction_files,
    metrics_artifact_status,
    metrics_inputs,
    publish_metrics_artifact,
    published_headline_metrics,
    score_competitor,
    to_long,
)
from experiments.benchmark.score_alphanovo_subset import species_metrics_artifact_status
from experiments.benchmark.staging import (
    bench_root,
    metrics_path,
    normalize_species,
    prediction_dir,
    temporary_sibling,
)
from external_model_evals.alphanovo import load_alphabet_contract

_TENSOR = re.compile(r"tensor\(\s*([-+0-9.eE]+)\s*\)")


def _alphanovo_cell_csv(pred_dir: Path, cell: DatasetCell, model: ModelSpec) -> Path | None:
    """Build and attest AlphaNovo cell metrics from complete species artifacts."""
    inputs = metrics_inputs(model, cell, pred_dir)
    if cell.hdf_dir is None:
        return None
    contract = model.alphabet_contract_for(cell.key)
    if contract is None:
        raise ValueError(f"{model.name}/{cell.key} requires a saved alphabet contract")
    alphabet = load_alphabet_contract(Path(contract))
    source_hdfs = {
        normalize_species(path.name): path for path in cell.hdf_dir.glob("*.hdf") if not path.name.startswith(".")
    }
    rows = []
    for species, sub in _complete_alphanovo_species(pred_dir, cell).items():
        valid, reason = species_metrics_artifact_status(
            sub, source_hdfs[species], alphabet, reference_repair=cell.reference_repair
        )
        if not valid:
            logger.warning("Rejecting unattested AlphaNovo species metrics: {}", reason)
            return None
        series = pd.read_csv(sub / f"{sub.name}_metrics.csv", index_col=0)["value"]

        def parse(value: object) -> float:
            match = _TENSOR.search(str(value))
            return float(match.group(1)) if match else float(value)

        rows.append({"name": sub.name, **{k: parse(v) for k, v in series.items()}})
    if not rows:
        return None
    out = pred_dir / f"{cell.key}_alphanovo.csv"
    temporary_csv = temporary_sibling(out, suffix=".tmp.csv")
    try:
        pd.DataFrame(rows).to_csv(temporary_csv, index=False)
        if inputs != metrics_inputs(model, cell, pred_dir):
            raise RuntimeError(f"scoring inputs changed while producing {out}; refusing to publish stale metrics")
        publish_metrics_artifact(temporary_csv, out, inputs)
    finally:
        temporary_csv.unlink(missing_ok=True)
    logger.info("Published AlphaNovo metrics and provenance: {}", out)
    return out


def _complete_alphanovo_species(pred_dir: Path, cell: DatasetCell) -> dict[str, Path]:
    """Return AlphaNovo species with complete charge-known native predictions.

    Parameters
    ----------
    pred_dir : Path
        Cell-level AlphaNovo prediction directory containing species subdirectories.
    cell : DatasetCell
        Dataset cell whose HDF files define expected prediction cardinality.

    Returns
    -------
    dict[str, Path]
        Complete artifacts keyed by normalized species name, with each value
        pointing to its species result directory.
    """
    if cell.hdf_dir is None or not cell.hdf_dir.is_dir():
        return {}
    source_hdfs = {
        normalize_species(path.name): path for path in cell.hdf_dir.glob("*.hdf") if not path.name.startswith(".")
    }
    complete: dict[str, Path] = {}
    for species_dir in sorted(path for path in pred_dir.iterdir() if path.is_dir() and not path.name.startswith(".")):
        species = normalize_species(species_dir.name)
        source_hdf = source_hdfs.get(species)
        if source_hdf is None:
            continue
        try:
            with h5py.File(source_hdf, "r") as handle:
                precursors = handle["library/precursor_df"]
                charge_column = "charge_observed" if "charge_observed" in precursors else "charge"
                expected_predictions = int((precursors[charge_column][:] > 0).sum())
        except (OSError, KeyError):
            logger.warning("Cannot validate AlphaNovo source HDF: {}", source_hdf)
            continue
        if result_artifacts_complete(
            species_dir,
            species_dir.name,
            expected_predictions=expected_predictions,
        ):
            complete[species] = species_dir
        else:
            logger.warning("Incomplete AlphaNovo artifact pair: {}", species_dir)
    return complete


def build_coverage_records(
    models: dict[str, ModelSpec],
    cells: dict[str, DatasetCell],
    root: Path,
) -> list[dict]:
    """Classify every (model, cell) pair by intended and observed coverage.

    A checkpoint can declare a restricted set of valid cells. Those pairs are
    recorded as ``"not_applicable"`` and are neither scored nor required by the
    final completeness gate. Intended pairs are ``"complete"`` when every
    expected species has a prediction, ``"partial"`` when at least one species
    is absent, and ``"missing"`` when the prediction directory does not exist.
    The ``done`` and ``expected`` columns remain count-based for display.

    For the "missing" case (pred_dir does not exist), done=0 and
    missing_species contains all expected species names derived from the MGF
    directory (best-effort; if mgf_dir is also absent, the list will be empty).

    For the "partial" case (pred_dir exists but at least one expected species
    is absent from predictions), missing_species is the set of normalized
    species names absent from:

    - AlphaNovo: prediction subdirectory names in pred_dir, each passed through
      ``normalize_species``
    - Competitors: output file stems after ``normalize_species``

    Both sides are canonicalized via ``normalize_species`` (lowercase,
    hyphens→underscores) so mixed-case or hyphenated MGF stems and
    prediction directory names compare correctly.

    Dot-prefixed entries are skipped on both sides: a quarantined artifact left
    beside its rerun is not evidence that a species was predicted.

    Parameters
    ----------
    models : dict[str, ModelSpec]
        Model specs keyed by name.
    cells : dict[str, DatasetCell]
        Dataset cells keyed by cell key.
    root : Path
        Benchmark root directory.

    Returns
    -------
    list[dict]
        One record per (model, cell) pair, each with keys:
        ``model``, ``cell``, ``done``, ``expected``, ``status``,
        ``missing_species``.
    """
    records: list[dict] = []
    for model in models.values():
        for cell in cells.values():
            expected_species = sorted(
                {normalize_species(p.name) for p in Path(cell.mgf_dir).glob("*.mgf") if not p.name.startswith(".")}
            )
            n_species = len(expected_species)

            if not model.applies_to(cell.key):
                records.append(
                    {
                        "model": model.name,
                        "cell": cell.key,
                        "done": 0,
                        "expected": n_species,
                        "status": "not_applicable",
                        "missing_species": [],
                    }
                )
                continue

            pred_dir = prediction_dir(root, model.name, cell.key)
            if not pred_dir.exists():
                missing_species = expected_species
                logger.warning(
                    "Cell {}/{}: pred_dir missing (0/{} species), missing={}",
                    model.name,
                    cell.key,
                    n_species,
                    missing_species,
                )
                records.append(
                    {
                        "model": model.name,
                        "cell": cell.key,
                        "done": 0,
                        "expected": n_species,
                        "status": "missing",
                        "missing_species": missing_species,
                    }
                )
                continue

            # Dot-prefixed entries are quarantined artifacts (e.g. a truncated
            # `.Oryzias_latipes.corrupt52128.csv` kept beside its rerun), and
            # pathlib's `*` matches them. Counting them inflates `done` and can
            # mask a genuinely absent species.
            if model.kind == "alphanovo":
                found = set(_complete_alphanovo_species(pred_dir, cell))
            else:
                found = {normalize_species(path.name) for path in _prediction_files(model, pred_dir)}
            done = len(found)

            missing_species = sorted(s for s in expected_species if s not in found)
            status = "complete" if not missing_species else "partial"

            if status == "partial":
                logger.warning(
                    "Cell {}/{}: partial ({}/{} species), missing={}",
                    model.name,
                    cell.key,
                    done,
                    n_species,
                    missing_species,
                )

            records.append(
                {
                    "model": model.name,
                    "cell": cell.key,
                    "done": done,
                    "expected": n_species,
                    "status": status,
                    "missing_species": missing_species,
                }
            )
    return records


def write_coverage(records: list[dict], path: Path) -> None:
    """Write coverage records to a CSV file.

    Serialises ``missing_species`` as a sorted semicolon-joined string.
    Creates parent directories as needed. Always writes the file even when
    all cells are missing or partial, so incomplete runs are still surfaced.

    Parameters
    ----------
    records : list[dict]
        Coverage records from :func:`build_coverage_records`.
    path : Path
        Output path for coverage.csv.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "model": r["model"],
            "cell": r["cell"],
            "done": r["done"],
            "expected": r["expected"],
            "status": r["status"],
            "missing_species": ";".join(sorted(r["missing_species"])),
        }
        for r in records
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def assert_coverage_complete(records: list[dict]) -> None:
    """Raise if any intended (model, cell) pair is not complete.

    The incremental aggregator tolerates partial coverage so it can run as cells
    finish, but a *final* suite run must guarantee every applicable model x cell
    combination was scored. Checkpoint/cell pairs explicitly marked
    ``not_applicable`` are excluded from this gate.

    Parameters
    ----------
    records : list[dict]
        Coverage records from :func:`build_coverage_records`.

    Raises
    ------
    ValueError
        If any applicable record has a status other than ``"complete"``,
        listing each incomplete ``model/cell(status)``.
    """
    incomplete = [r for r in records if r["status"] not in {"complete", "not_applicable"}]
    if incomplete:
        summary = ", ".join(f"{r['model']}/{r['cell']}({r['status']})" for r in incomplete)
        raise ValueError(f"coverage incomplete: {len(incomplete)} model x cell pair(s) not complete: {summary}")


def _has_aggregatable_predictions(record: dict) -> bool:
    """Return whether a coverage record can contribute observed metrics.

    Partial cells remain eligible so their available species can be shown next
    to explicit missing-species indicators. Missing and intentionally
    inapplicable cells cannot contribute.
    """
    return record["status"] in {"complete", "partial"}


def _metric_artifact_issues(metrics: pd.DataFrame, model: ModelSpec, cell: DatasetCell) -> list[str]:
    """Describe missing species, unexpected species, or missing headline metrics."""
    expected = {
        normalize_species(path.name) for path in Path(cell.mgf_dir).glob("*.mgf") if not path.name.startswith(".")
    }
    observed = {normalize_species(str(species)) for species in metrics["species"].dropna()}
    issues = []
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing:
        issues.append(f"{model.name}/{cell.key}(missing species: {','.join(missing)})")
    if extra:
        issues.append(f"{model.name}/{cell.key}(unexpected species: {','.join(extra)})")

    key_counts: dict[tuple[str, str], int] = {}
    for row in metrics[["species", "metric"]].itertuples(index=False):
        if pd.isna(row.species) or pd.isna(row.metric):
            continue
        key = (normalize_species(str(row.species)), str(row.metric))
        key_counts[key] = key_counts.get(key, 0) + 1
    duplicate_keys = sorted(key for key, count in key_counts.items() if count > 1)
    if duplicate_keys:
        duplicates = ",".join(f"{species}/{metric}" for species, metric in duplicate_keys)
        issues.append(f"{model.name}/{cell.key}(duplicate metrics: {duplicates})")

    finite = metrics[pd.to_numeric(metrics["value"], errors="coerce").map(isfinite)]
    observed_pairs = {
        (normalize_species(str(row.species)), str(row.metric))
        for row in finite[["species", "metric"]].itertuples(index=False)
        if pd.notna(row.species) and pd.notna(row.metric)
    }
    required = published_headline_metrics(model)
    missing_metrics = [
        f"{species}/{metric_name}"
        for species in sorted(expected)
        for metric_name, metric in required.items()
        if (species, metric) not in observed_pairs
    ]
    if missing_metrics:
        issues.append(f"{model.name}/{cell.key}(missing finite metrics: {','.join(missing_metrics)})")
    return issues


def _load_metric_artifact(
    model: ModelSpec,
    cell: DatasetCell,
    root: Path,
    *,
    aggregate_only: bool,
    require_complete: bool,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Load only provenance-matching metrics, refreshing them when permitted."""
    pred_dir = prediction_dir(root, model.name, cell.key)
    csv = (
        pred_dir / f"{cell.key}_alphanovo.csv"
        if model.kind == "alphanovo"
        else metrics_path(root, f"{model.name}_{cell.key}")
    )
    reusable, reason = metrics_artifact_status(csv, model, cell, pred_dir)
    if not reusable:
        if aggregate_only:
            return None, [f"{model.name}/{cell.key}(unusable metrics provenance: {reason})"]
        logger.info("Refreshing metrics artifact {}: {}", csv, reason)
        if model.kind == "alphanovo":
            rebuilt = _alphanovo_cell_csv(pred_dir, cell, model)
            if rebuilt is None:
                return None, [f"{model.name}/{cell.key}(missing complete AlphaNovo metrics sources)"]
            csv = rebuilt
        else:
            score_competitor(model, cell, pred_dir, csv, force=True)
        typer.echo(f"refreshed {csv}")
    else:
        typer.echo(f"reused {csv}")

    metrics = to_long(csv, model, cell)
    still_valid, reason = metrics_artifact_status(csv, model, cell, pred_dir)
    if not still_valid:
        return None, [f"{model.name}/{cell.key}(metrics changed while loading: {reason})"]
    issues = _metric_artifact_issues(metrics, model, cell) if require_complete else []
    return metrics, issues


def main(runtag: str = DEFAULT_RUNTAG, *, aggregate_only: bool = False, require_complete: bool = False) -> None:
    """Aggregate the suite master table.

    Parameters
    ----------
    runtag : str
        Suite run tag selecting the bench root.
    aggregate_only : bool
        If True, never invoke the memory-heavy competitor scorer or rebuild
        AlphaNovo metrics. Only provenance-matching CSV/sidecar pairs written
        by per-cell scoring jobs are accepted; missing or stale provenance
        fails loudly.
    require_complete : bool
        If True, hard-fail when any model x cell pair is missing or partial,
        or when a scored metric artifact is absent, stale, omits an expected
        species, or lacks a finite headline metric for an expected species.
        Writes ``coverage.csv`` before applying the strict gates. Defaults to
        False to preserve incremental re-runs as cells finish.
    """
    models = load_models(CFG / "models.yaml")
    cells = load_datasets(CFG / "datasets.yaml")
    root = bench_root(runtag)
    longs: list[pd.DataFrame] = []
    metric_issues: list[str] = []

    records = build_coverage_records(models, cells, root)
    write_coverage(records, root / "coverage.csv")

    n_complete = sum(1 for r in records if r["status"] == "complete")
    n_partial = sum(1 for r in records if r["status"] == "partial")
    n_missing = sum(1 for r in records if r["status"] == "missing")
    n_not_applicable = sum(1 for r in records if r["status"] == "not_applicable")
    typer.echo(
        f"coverage: {n_complete} complete, {n_partial} partial, {n_missing} missing, {n_not_applicable} not applicable"
    )

    if require_complete:
        assert_coverage_complete(records)

    for r in records:
        if not _has_aggregatable_predictions(r):
            continue
        model = models[r["model"]]
        cell = cells[r["cell"]]
        done = r["done"]
        n_species = r["expected"]

        long, issues = _load_metric_artifact(
            model,
            cell,
            root,
            aggregate_only=aggregate_only,
            require_complete=require_complete,
        )
        metric_issues.extend(issues)
        if long is not None:
            longs.append(long)
            typer.echo(f"included {model.name} x {cell.key} ({done}/{n_species})")

    if metric_issues:
        raise ValueError(f"metric artifacts incomplete: {', '.join(metric_issues)}")

    if not longs:
        typer.echo("no complete cells to aggregate yet")
        return
    master = build_master_table(longs)
    csv_path, _parq_path = write_master(master, root)
    typer.echo(f"master table: {master.shape} -> {csv_path}")
    typer.echo(f"models: {sorted(master['model'].unique())}")
    typer.echo(f"cells: {sorted(master['dataset'].unique())}")


if __name__ == "__main__":
    typer.run(main)
