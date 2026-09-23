"""Score every competitor on one dataset cell from a single ground-truth parse.

The per-model scorer parses the cell's MGF ground truth itself, so a twelve-model
cell parsed its ground truth twelve times for metrics and twelve more for the PSM
export. On the nine-species cell that is 24 passes over 13 GB, and MGF parsing is
interpreter-bound at roughly one core: it dominated the ~1 h wall clock of a full
rescore while the node sat at 6 % utilisation.

This driver inverts the loop. The unit of work is one species: parse its ground
truth once, then score every applicable model against it and emit that species'
metrics row and PSM rows from the same tokens. Species are independent, so they
run in a process pool. Parse work drops from 24x to 1x per cell and the remaining
work spreads across cores.

Per-model metrics CSVs and PSM tables are published through the same atomic,
provenance-attested writers the per-model path uses, so artifacts are
byte-comparable with the ones it produced.
"""

import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.bootstrap_metrics import _competitor_loader
from experiments.benchmark.export_psm import psm_inputs, publish_psm_frame
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import (
    _prediction_files,
    hdf_keeps_all_spectra,
    metrics_inputs,
    publish_metrics_artifact,
)
from experiments.benchmark.staging import bench_root, metrics_path, prediction_dir, temporary_sibling
from external_model_evals._common import published_metric_names
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    calculate_metrics,
    extract_species_name,
    prepare_file_pair,
    prepare_ground_truth,
    psm_rows,
)

# One worker holds a species' ground truth plus one model's predictions at a
# time. The largest registered species is 1.6 GB of MGF, which peaks near 12 GB
# resident, so the pool is capped rather than sized to the core count.
WORKERS_MAX = 12


def _competitor_models(models: dict[str, ModelSpec], cell_key: str) -> list[ModelSpec]:
    """Return the competitor models registered for one cell, in registry order."""
    selected = [m for m in models.values() if m.kind != "alphanovo" and m.applies_to(cell_key)]
    assert selected, f"no competitor model applies to {cell_key}"
    return selected


def _prediction_path(model: ModelSpec, pred_dir: Path, species_name: str) -> Path | None:
    """Return this model's prediction file for one species, or None when absent."""
    matches = [path for path in _prediction_files(model, pred_dir) if extract_species_name(path.name) == species_name]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"{model.name}/{species_name}: {len(matches)} prediction files, expected one")
    return matches[0]


def _target_hdf(cell: DatasetCell, species_name: str) -> Path:
    """Return the HDF whose rows define this species' shared denominator."""
    if cell.hdf_dir is None:
        raise ValueError(f"{cell.key} has no HDF directory for denominator alignment")
    matches = [path for path in Path(cell.hdf_dir).glob("*.hdf") if extract_species_name(path.name) == species_name]
    if len(matches) != 1:
        raise ValueError(f"{cell.key}/{species_name}: expected one target HDF, found {len(matches)}")
    return matches[0]


def _loader(model: ModelSpec) -> Callable[[str], LoadedPredictions | None]:
    """Return the prediction loader for a model's saved output format."""
    assert model.score_sub is not None, f"{model.name} has no score_sub"
    return _competitor_loader(model.score_sub, model.prediction_column)


def score_species(  # noqa: PLR0913
    cell_key: str,
    species_name: str,
    mgf_path: str,
    runtag: str,
    shard_dir: str,
    *,
    accept_malformed_pyroglu: bool,
) -> dict[str, dict[str, float | dict[str, float]]]:
    """Score every applicable competitor on one species from one parse.

    Runs in a pool worker. PSM rows are written to a per-species shard instead
    of returned, so peak memory stays bounded by one species rather than the
    whole cell.

    Parameters
    ----------
    cell_key, species_name : str
        Registered cell and its canonical species key.
    mgf_path : str
        Ground-truth MGF for this species.
    runtag : str
        Suite run tag selecting the bench root.
    shard_dir : str
        Directory receiving ``<model>.<species>.psm.csv`` shards.

    accept_malformed_pyroglu : bool
        Whether the MGF parser retains the benchmark's known malformed
        pyro-Glu encodings before HDF alignment.
    Returns
    -------
    dict
        Metrics keyed by model name, one entry per model that has predictions.
    """
    models = load_models(CFG / "models.yaml")
    cell = load_datasets(CFG / "datasets.yaml")[cell_key]
    root = bench_root(runtag)

    started = time.perf_counter()
    prepared = prepare_ground_truth(
        mgf_path,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
        target_hdf=_target_hdf(cell, species_name),
        reference_repair=cell.reference_repair,
    )
    n_spectra = len(prepared.sequence)
    assert n_spectra > 0, f"{cell_key}/{species_name}: ground truth is empty"
    parsed_at = time.perf_counter()
    logger.info(f"{cell_key}/{species_name}: parsed {n_spectra} spectra in {parsed_at - started:.1f}s")

    metrics: dict[str, dict[str, float | dict[str, float]]] = {}
    for model in _competitor_models(models, cell_key):
        prediction = _prediction_path(model, prediction_dir(root, model.name, cell_key), species_name)
        if prediction is None:
            logger.warning(f"{model.name}/{cell_key}/{species_name}: no prediction file, skipping")
            continue
        model_started = time.perf_counter()
        pair = prepare_file_pair(
            str(prediction),
            mgf_path,
            _loader(model),
            prepared=prepared,
        )
        assert len(pair.predictions) == n_spectra
        results = calculate_metrics(
            pair.predictions,
            pair.targets,
            pair.alphabet,
            pair.precursor_mz,
            pair.charge,
            pair.confidence,
            metric_names=published_metric_names(model_name=model.name, score_sub=model.score_sub),
        )
        # Tensor scalars otherwise require resource-sharing sockets across workers.
        metrics[model.name] = {
            name: {key: float(component) for key, component in value.items()}
            if isinstance(value, dict)
            else float(value)
            for name, value in results.items()
        }
        rows = psm_rows(species_name, pair.predictions, pair.targets, pair.confidence, pair.alphabet)
        pd.DataFrame(rows).to_csv(Path(shard_dir) / f"{model.name}.{species_name}.psm.csv", index=False)
        logger.info(f"{cell_key}/{species_name}/{model.name}: scored in {time.perf_counter() - model_started:.1f}s")

    logger.info(
        f"{cell_key}/{species_name}: {len(metrics)} models in {time.perf_counter() - started:.1f}s "
        f"(parse {parsed_at - started:.1f}s)"
    )
    return metrics


def _publish_metrics(
    model: ModelSpec,
    cell: DatasetCell,
    root: Path,
    rows: list[dict],
    inputs: dict[str, object],
) -> Path:
    """Write one model's per-species metrics CSV with its provenance sidecar."""
    assert rows, f"{model.name}/{cell.key}: no metrics rows to publish"
    frame = pd.DataFrame(rows)
    frame = frame[["species", *[c for c in frame.columns if c != "species"]]]

    out_csv = metrics_path(root, f"{model.name}_{cell.key}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    staged = temporary_sibling(out_csv, suffix=".tmp.csv")
    staged.unlink(missing_ok=True)
    try:
        frame.to_csv(staged, index=False)
        publish_metrics_artifact(staged, out_csv, inputs)
    finally:
        staged.unlink(missing_ok=True)
    return out_csv


def _publish_psm(
    model: ModelSpec,
    cell: DatasetCell,
    root: Path,
    shards: list[Path],
    inputs: dict[str, object],
) -> Path | None:
    """Concatenate a model's per-species PSM shards into its published table."""
    assert shards, f"{model.name}/{cell.key}: no PSM shards to publish"
    frame = pd.concat([pd.read_csv(shard) for shard in sorted(shards)], ignore_index=True)
    return publish_psm_frame(model, cell, root, frame, inputs)


def _input_snapshots(
    models: list[ModelSpec],
    cell: DatasetCell,
    root: Path,
    *,
    accept_malformed_pyroglu: bool,
) -> dict[str, tuple[dict[str, object], dict[str, object]]]:
    """Capture metrics and PSM provenance before or after scoring."""
    snapshots = {}
    for model in models:
        pred_dir = prediction_dir(root, model.name, cell.key)
        snapshots[model.name] = (
            metrics_inputs(
                model,
                cell,
                pred_dir,
                accept_malformed_pyroglu=accept_malformed_pyroglu,
            ),
            psm_inputs(model, cell, pred_dir),
        )
    return snapshots


def score_cell(cell_key: str, runtag: str = DEFAULT_RUNTAG, workers: int | None = None) -> None:
    """Score every competitor on one cell, parsing each species' truth once.

    Parameters
    ----------
    cell_key : str
        Registered dataset cell.
    runtag : str
        Suite run tag selecting the bench root.
    workers : int, optional
        Pool size. Defaults to the allocated CPU count, capped at
        :data:`WORKERS_MAX` and at the species count.
    """
    cells = load_datasets(CFG / "datasets.yaml")
    if cell_key not in cells:
        raise typer.BadParameter(f"unknown cell: {cell_key}")
    cell = cells[cell_key]
    models = _competitor_models(load_models(CFG / "models.yaml"), cell_key)
    root = bench_root(runtag)

    mgfs = sorted(Path(cell.mgf_dir).glob("*.mgf"))
    assert mgfs, f"{cell_key}: no MGF files under {cell.mgf_dir}"
    species = {extract_species_name(path.name): path for path in mgfs}
    assert len(species) == len(mgfs), f"{cell_key}: duplicate species keys among {len(mgfs)} MGF files"
    accept_malformed_pyroglu = hdf_keeps_all_spectra(cell)
    input_snapshots = _input_snapshots(
        models,
        cell,
        root,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )

    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    pool_size = min(workers or allocated, WORKERS_MAX, len(species))
    assert pool_size >= 1

    shard_dir = root / "psm" / f".shards_{cell_key}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"{cell_key}: {len(species)} species x {len(models)} models on {pool_size} workers")

    per_species: dict[str, dict[str, dict[str, float | dict[str, float]]]] = {}
    with ProcessPoolExecutor(max_workers=pool_size) as pool:
        futures = {
            name: pool.submit(
                score_species,
                cell_key,
                name,
                str(path),
                runtag,
                str(shard_dir),
                accept_malformed_pyroglu=accept_malformed_pyroglu,
            )
            for name, path in species.items()
        }
        for name, future in futures.items():
            per_species[name] = future.result()
            logger.info(f"{cell_key}/{name}: scored {len(per_species[name])} models")
    current_inputs = _input_snapshots(
        models,
        cell,
        root,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    if current_inputs != input_snapshots:
        raise RuntimeError(f"{cell_key}: scoring inputs changed while workers were running")

    for model in models:
        rows = [
            {"species": name, **per_species[name][model.name]} for name in species if model.name in per_species[name]
        ]
        if not rows:
            logger.warning(f"{model.name}/{cell_key}: no species produced metrics, nothing published")
            continue
        shards = [shard_dir / f"{model.name}.{name}.psm.csv" for name in species if model.name in per_species[name]]
        assert len(shards) == len(rows)
        metric_inputs, psm_input = input_snapshots[model.name]
        typer.echo(f"{_publish_metrics(model, cell, root, rows, metric_inputs)} ({len(rows)}/{len(species)} species)")
        typer.echo(f"{_publish_psm(model, cell, root, shards, psm_input)}")

    for shard in shard_dir.glob("*.psm.csv"):
        shard.unlink()
    shard_dir.rmdir()


app = typer.Typer(add_completion=False)


@app.command()
def main(
    cell_key: str = typer.Argument(..., help="Registered dataset cell to score."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, "--runtag", help="Suite run tag."),
    workers: int | None = typer.Option(None, "--workers", help="Pool size; defaults to the allocated CPUs."),
) -> None:
    """Score one cell's competitors from a single ground-truth parse per species."""
    score_cell(cell_key, runtag, workers)


if __name__ == "__main__":
    app()
