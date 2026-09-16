"""Audit symmetric scoring against original saved predictions and annotations."""

import csv
import json
import os
import subprocess
import sys
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import typer
from loguru import logger

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import mass_peptide_match
from experiments.benchmark.audit_tokenization import (
    _compare_arrays,
    _macro_summary,
    _metric_rows,
    _source_identity,
    _statistics,
    _target_identity,
    _tasks,
    _write_json,
)
from experiments.benchmark.bootstrap_metrics import (
    _alphanovo_inputs,
    _cache_arrays,
    _reduce,
    _row_hash,
    _sha256,
    _species_path,
    _token_rows,
)
from experiments.benchmark.registry import load_datasets, load_models
from experiments.benchmark.score import hdf_keeps_all_spectra, scoring_implementation_identity
from experiments.benchmark.score_alphanovo_subset import load_alphabet_contract, prepare_alphanovo_pair
from experiments.benchmark.score_cell import _competitor_models, _loader, _prediction_path, _target_hdf
from experiments.benchmark.scoring_validation import annotation_masses, validate_mass_rows
from experiments.benchmark.staging import bench_root, prediction_dir
from external_model_evals.external_model_helpers import (
    PreparedFilePair,
    PreparedGroundTruth,
    prepare_file_pair,
    prepare_ground_truth,
    prepare_hdf_ground_truth,
)

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = WORKSPACE / "outputs/tokenization_audit/results"
DEFAULT_OUTPUT = WORKSPACE / "outputs/scoring_audit/results"
DEFAULT_LEGACY_SOURCE = WORKSPACE / "outputs/tokenization_audit/before"
app = typer.Typer(add_completion=False)


def pooled_statistics(groups: list[dict[str, np.ndarray]]) -> dict[str, float]:
    """Reduce pooled spectrum counts and one global confidence ranking.

    Parameters
    ----------
    groups : list[dict[str, numpy.ndarray]]
        Per-species metric arrays with identical fields.

    Returns
    -------
    dict[str, float]
        Spectrum-pooled metrics, including globally thresholded FDR recall.
    """
    if not groups or any(group.keys() != groups[0].keys() for group in groups):
        raise ValueError("pooled statistics require matching array fields")
    arrays = {key: np.concatenate([group[key] for group in groups]) for key in groups[0]}
    return _reduce(arrays, np.ones(len(arrays["pep_match"]), dtype=np.int64))


def paired_recall_interval(
    pairs: list[tuple[np.ndarray, np.ndarray]], *, seed: int, replicates: int = 10000
) -> tuple[float, float]:
    """Bootstrap a paired recall difference with equal species weights.

    Parameters
    ----------
    pairs : list[tuple[numpy.ndarray, numpy.ndarray]]
        Aligned before/after correctness arrays for each species.
    seed : int
        Reproducible random seed.
    replicates : int, default=10000
        Number of within-species spectrum resamples.

    Returns
    -------
    tuple[float, float]
        Percentile 95% interval for the mean paired recall change. Species
        remain fixed; this does not estimate variation across unseen species.
    """
    rng = np.random.default_rng(seed)
    draws = np.zeros(replicates)
    for before, after in pairs:
        if len(before) != len(after) or len(before) == 0:
            raise ValueError("paired recall requires nonempty aligned rows")
        delta = after.astype(np.int8) - before.astype(np.int8)
        probabilities = np.bincount(delta + 1, minlength=3) / len(delta)
        sampled = rng.multinomial(len(delta), probabilities, size=replicates)
        draws += (sampled[:, 2] - sampled[:, 0]) / len(delta) / len(pairs)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def _output(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(WORKSPACE / "outputs"):
        raise ValueError("audit output must remain inside repository outputs")
    return path


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return dict(loaded)


def authenticated_arrays(path: Path, digest: str) -> dict[str, np.ndarray]:
    """Load baseline arrays only when they match the scorer's output digest.

    Parameters
    ----------
    path : pathlib.Path
        Baseline NPZ produced by the frozen legacy scorer.
    digest : str
        SHA-256 recorded immediately after that scorer wrote the array file.

    Returns
    -------
    dict[str, numpy.ndarray]
        Authenticated per-spectrum arrays in their original order.
    """
    if _sha256(path) != digest:
        raise ValueError(f"baseline array digest mismatch: {path}")
    return _arrays(path)


def _regenerate_baseline(task_index: int, source_root: Path, output: Path) -> dict:
    source_root = source_root.resolve()
    runner = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name='__main__')"
    command = [
        sys.executable,
        "-B",
        "-c",
        runner,
        str(source_root),
        str(WORKSPACE / "experiments/benchmark/audit_tokenization.py"),
        "evaluate-species",
        str(task_index),
        str(output),
        str(source_root),
        "--include-legacy-alphanovo",
    ]
    with (output.parent / "legacy.log").open("x") as log:
        subprocess.run(  # noqa: S603 - Explicit frozen source and driver execute without a shell.
            command, cwd=source_root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1700
        )
    baseline = json.loads((output / "summary.json").read_text())
    if baseline["missing_models"]:
        raise ValueError("legacy scorer did not cover every applicable model")
    return baseline


def _save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def _mass_rows(alphabet: Alphabet, tokens: object) -> list[list[float]]:
    return [[float(alphabet.idx_to_mass[token]) for token in row] for row in _token_rows(alphabet, tokens)]


def _write_changes(
    path: Path,
    prepared: PreparedGroundTruth,
    pair: PreparedFilePair,
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
) -> None:
    changed = np.zeros(len(after["pep_match"]), dtype=bool)
    for field in ("pep_match", "pred_nonempty", "aa_matches", "aa_predicted", "aa_target"):
        changed |= before[field] != after[field]
    prediction_rows = _token_rows(pair.alphabet, pair.predictions)
    with path.open("x") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "target_row",
                "source_row",
                "sequence",
                "mods",
                "mod_sites",
                "prediction_tokens",
                "before_correct",
                "after_correct",
            ]
        )
        for index in np.flatnonzero(changed):
            writer.writerow(
                [
                    index,
                    int(prepared.retained_source_rows[index]),
                    prepared.sequence[index],
                    prepared.mods[index],
                    prepared.mod_sites[index],
                    "".join(pair.alphabet.idx_to_tok[token] for token in prediction_rows[index]),
                    int(before["pep_match"][index]),
                    int(after["pep_match"][index]),
                ]
            )


@app.command()
def evaluate_species(  # noqa: C901, PLR0912, PLR0915 - One audit preserves the full input-to-result verification chain.
    task_index: int,
    output_root: Path = DEFAULT_OUTPUT,
    baseline_root: Path = DEFAULT_BASELINE,
    source_root: Path = WORKSPACE,
    legacy_source_root: Path = DEFAULT_LEGACY_SOURCE,
) -> None:
    """Score every model on one species, validating every reference mass row."""
    source_root = source_root.resolve()
    if not Path(prepare_file_pair.__code__.co_filename).resolve().is_relative_to(source_root):
        raise ValueError("scorer imports did not resolve inside the requested source snapshot")
    driver_hashes = {
        name: _sha256(WORKSPACE / "experiments/benchmark" / name)
        for name in ("audit_scoring.py", "audit_tokenization.py")
    }
    if any(_sha256(source_root / "experiments/benchmark" / name) != digest for name, digest in driver_hashes.items()):
        raise ValueError("audit drivers differ from the frozen source snapshot")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) * 2)
    tasks = _tasks(source_root)
    if not 0 <= task_index < len(tasks):
        raise ValueError("task index outside registered species")
    cell_key, species, mgf = tasks[task_index]
    out = _output(output_root) / cell_key / species
    out.mkdir(parents=True, exist_ok=False)
    (out / "after").mkdir()
    logger.add(out / "audit.log")
    source = _source_identity(source_root)
    cells = load_datasets(source_root / "experiments/benchmark/config/datasets.yaml")
    models = load_models(source_root / "experiments/benchmark/config/models.yaml")
    cell = cells[cell_key]
    hdf = _target_hdf(cell, species)
    original_baseline_dir = baseline_root.resolve() / cell_key / species / "before"
    original_baseline = json.loads((original_baseline_dir / "summary.json").read_text())
    baseline_dir = out / "before"
    baseline = _regenerate_baseline(task_index, legacy_source_root, baseline_dir)
    baseline_summary_sha256 = _sha256(baseline_dir / "summary.json")
    if baseline["source"]["sha256"] != original_baseline["source"]["sha256"]:
        raise ValueError("regenerated baseline did not use the original scorer source")
    input_hashes = {"mgf_sha256": _sha256(mgf), "hdf_sha256": _sha256(hdf)}
    if any(baseline[key] != value or original_baseline[key] != value for key, value in input_hashes.items()):
        raise ValueError("original audit inputs changed; cannot compare saved baseline")
    prepared = prepare_ground_truth(str(mgf), target_hdf=hdf, accept_malformed_pyroglu=hdf_keeps_all_spectra(cell))
    if _target_identity(prepared) != baseline["target_rows_sha256"] or len(prepared.sequence) != baseline["n_spectra"]:
        raise ValueError("original annotated target rows or denominator changed")
    original_hdf = prepare_hdf_ground_truth(hdf)
    expected_masses = [
        annotation_masses(*row)
        for row in zip(original_hdf.sequence, original_hdf.mods, original_hdf.mod_sites, strict=True)
    ]
    if len(expected_masses) != len(prepared.sequence):
        raise ValueError("prepared reference denominator differs from original HDF")
    native = models["AlphaNovo"]
    root = bench_root("20260628")
    comparisons = []
    target_hashes = set()
    model_inputs = {}
    for model in [*_competitor_models(models, cell_key), native]:
        old_metadata = baseline["models"][model.name]
        old = authenticated_arrays(baseline_dir / f"{model.name}.npz", old_metadata["array_sha256"])
        pred_dir = prediction_dir(root, model.name, cell_key)
        legacy_predictions = None
        legacy_alphabet = None
        if model.kind == "alphanovo":
            species_dir = _species_path(
                [path for path in pred_dir.iterdir() if path.is_dir()], species, "AlphaNovo predictions"
            )
            prediction = species_dir / f"{species_dir.name}_predictions.csv"
            contract = Path(model.alphabet_contract_for(cell_key))
            legacy_alphabet = load_alphabet_contract(contract)
            contract_hash = _sha256(contract)
            legacy_predictions, _legacy_targets, _legacy_confidence = _alphanovo_inputs(prediction, hdf)
            if old_metadata["alphabet_contract_sha256"] != contract_hash:
                raise ValueError("AlphaNovo source alphabet changed between legacy and corrected scoring")
            digest = _sha256(prediction)
            pair = prepare_alphanovo_pair(prediction, hdf, legacy_alphabet, prepared=prepared)
            if _sha256(contract) != contract_hash:
                raise ValueError("AlphaNovo alphabet contract changed during audit")
            model_inputs[model.name] = {"alphabet_contract": str(contract), "alphabet_contract_sha256": contract_hash}
        else:
            prediction = _prediction_path(model, pred_dir, species)
            if prediction is None:
                raise FileNotFoundError(f"missing {model.name}/{cell_key}/{species}")
            digest = _sha256(prediction)
            if digest != baseline["models"][model.name]["prediction_sha256"]:
                raise ValueError(f"saved prediction changed since original audit: {prediction}")
            if _statistics(old)["metrics"] != original_baseline["models"][model.name]["metrics"]:
                raise ValueError("regenerated baseline arrays do not reproduce original recorded metrics")
            pair = prepare_file_pair(str(prediction), str(mgf), _loader(model), prepared=prepared)
            model_inputs[model.name] = {"baseline_array_sha256": _sha256(baseline_dir / f"{model.name}.npz")}
        if digest != old_metadata["prediction_sha256"]:
            raise ValueError("raw predictions changed between legacy and corrected scoring")
        if len(old["pep_match"]) != len(expected_masses):
            raise ValueError(f"{model.name}: baseline denominator differs from HDF")
        observed_masses = _mass_rows(pair.alphabet, pair.targets)
        validated = validate_mass_rows(expected_masses, observed_masses)
        target_rows = _token_rows(pair.alphabet, pair.targets)
        target_hashes.add(_row_hash(pair.alphabet, target_rows))
        new = _cache_arrays(pair.predictions, target_rows, pair.confidence, pair.alphabet)
        pred_masses = _mass_rows(pair.alphabet, pair.predictions)
        independent_correct = np.fromiter(
            (mass_peptide_match(target, pred) for target, pred in zip(expected_masses, pred_masses, strict=True)),
            dtype=bool,
            count=len(expected_masses),
        )
        if not np.array_equal(independent_correct, new["pep_match"].astype(bool)):
            raise ValueError(f"{model.name}: annotated-mass correctness disagrees with cached metrics")
        if legacy_predictions is not None:
            assert legacy_alphabet is not None
            native_rows = [list(map(int, row)) for row in legacy_predictions]
            for index, (tokens, masses) in enumerate(zip(native_rows, pred_masses, strict=True)):
                expected = [
                    float("nan") if token == legacy_alphabet.unk_idx else float(legacy_alphabet.idx_to_mass[token])
                    for token in tokens
                    if token == legacy_alphabet.unk_idx or token not in legacy_alphabet.special_indices
                ]
                if len(expected) != len(masses) or not np.allclose(
                    expected, masses, atol=0.001, rtol=0, equal_nan=True
                ):
                    raise ValueError(f"AlphaNovo prediction remapping changed emitted masses at row {index}")
        if _sha256(prediction) != digest:
            raise ValueError(f"prediction changed during scoring: {prediction}")
        model_inputs[model.name].update(prediction=str(prediction), prediction_sha256=digest)
        weights = np.ones(len(expected_masses), dtype=np.int64)
        before_metrics, after_metrics = _reduce(old, weights), _reduce(new, weights)
        if before_metrics.keys() != after_metrics.keys():
            raise ValueError("confidence/metric availability changed")
        comparisons.append(
            {
                "model": model.name,
                **_compare_arrays(old, new),
                "before_emitted": int(old["pred_nonempty"].sum()),
                "after_emitted": int(new["pred_nonempty"].sum()),
                "reference_rows_independently_validated": validated,
                "unresolved_predictions": sum(any(not np.isfinite(mass) for mass in row) for row in pred_masses),
                "metrics": {
                    metric: {"before": value, "after": after_metrics[metric], "delta": after_metrics[metric] - value}
                    for metric, value in before_metrics.items()
                },
            }
        )
        _save_arrays(out / "after" / f"{model.name}.npz", new)
        _write_changes(out / f"{model.name}_changes.csv", prepared, pair, old, new)
        model_inputs[model.name].update(
            {
                "before_array_sha256": _sha256(out / "before" / f"{model.name}.npz"),
                "after_array_sha256": _sha256(out / "after" / f"{model.name}.npz"),
                "changes_sha256": _sha256(out / f"{model.name}_changes.csv"),
            }
        )
        logger.info(
            f"{cell_key}/{species}/{model.name}: {validated} reference rows verified; {comparisons[-1]['gained_correct']} gained, {comparisons[-1]['lost_correct']} lost"
        )
    if len(target_hashes) != 1:
        raise ValueError("models did not score identical reference masses")
    if source != _source_identity(source_root):
        raise ValueError("scoring source changed during audit")
    if any(_sha256(WORKSPACE / "experiments/benchmark" / name) != digest for name, digest in driver_hashes.items()):
        raise ValueError("audit drivers changed during scoring")
    if input_hashes != {"mgf_sha256": _sha256(mgf), "hdf_sha256": _sha256(hdf)}:
        raise ValueError("reference inputs changed during audit")
    result = {
        "dataset": cell_key,
        "species": species,
        "n_spectra": len(expected_masses),
        "before_source_sha256": baseline["source"]["sha256"],
        "after_source_sha256": source["sha256"],
        "baseline_summary_sha256": baseline_summary_sha256,
        "legacy_driver_sha256": baseline["driver_sha256"],
        "scoring_implementation_sha256": scoring_implementation_identity(),
        "runtime_versions": {
            package: package_version(package) for package in ("alphabase", "numpy", "pandas", "torch")
        },
        "original_baseline_summary_sha256": _sha256(original_baseline_dir / "summary.json"),
        "target_rows_sha256": _target_identity(prepared),
        "target_mass_sha256": next(iter(target_hashes)),
        "comparisons": comparisons,
        "missing_models": [],
        "model_inputs": model_inputs,
        "source": source,
        **input_hashes,
    }
    _write_json(out / "comparison.json", result)
    pd.DataFrame(_metric_rows([result])).to_csv(out / "comparison.csv", index=False, mode="x")


@app.command()
def aggregate(output_root: Path = DEFAULT_OUTPUT, source_root: Path = WORKSPACE) -> None:
    """Require complete coverage and emit separate macro and pooled results."""
    out = _output(output_root)
    results = [
        json.loads((out / cell / species / "comparison.json").read_text()) for cell, species, _ in _tasks(source_root)
    ]
    for key in ("before_source_sha256", "after_source_sha256"):
        if len({result[key] for result in results}) != 1:
            raise ValueError(f"species scores used different source snapshots: {key}")
    models = load_models(source_root / "experiments/benchmark/config/models.yaml")
    for result in results:
        expected = {model.name for model in _competitor_models(models, result["dataset"])} | {"AlphaNovo"}
        if {row["model"] for row in result["comparisons"]} != expected:
            raise ValueError("audit model coverage does not match the registry")
        for row in result["comparisons"]:
            if row["reference_rows_independently_validated"] != result["n_spectra"]:
                raise ValueError("some reference rows were not independently validated")
            for version in ("before", "after"):
                array_path = out / result["dataset"] / result["species"] / version / f"{row['model']}.npz"
                if _sha256(array_path) != result["model_inputs"][row["model"]][f"{version}_array_sha256"]:
                    raise ValueError(f"audit arrays changed after scoring: {array_path}")
    macro = _macro_summary(results)
    macro["paired_delta_ci_low"] = np.nan
    macro["paired_delta_ci_high"] = np.nan
    pooled = []
    for (cell, model), frame in macro.groupby(["dataset", "model"], sort=True):
        species = [result["species"] for result in results if result["dataset"] == cell]
        before = [_arrays(out / cell / name / "before" / f"{model}.npz") for name in species]
        after = [_arrays(out / cell / name / "after" / f"{model}.npz") for name in species]
        low, high = paired_recall_interval(
            [(old["pep_match"], new["pep_match"]) for old, new in zip(before, after, strict=True)], seed=42
        )
        index = frame.loc[frame["metric"].eq("pep_recall")].index
        macro.loc[index, ["paired_delta_ci_low", "paired_delta_ci_high"]] = [low, high]
        old_values, new_values = pooled_statistics(before), pooled_statistics(after)
        pooled.extend(
            {
                "dataset": cell,
                "model": model,
                "metric": metric,
                "before": value,
                "after": new_values[metric],
                "delta": new_values[metric] - value,
            }
            for metric, value in old_values.items()
        )
    macro.to_csv(out / "macro_summary.csv", index=False, mode="x")
    pd.DataFrame(pooled).to_csv(out / "pooled_summary.csv", index=False, mode="x")
    pd.DataFrame(_metric_rows(results)).to_csv(out / "species_summary.csv", index=False, mode="x")
    _write_json(
        out / "summary.json",
        {
            "macro_aggregation": "equal-weight species mean",
            "pooled_aggregation": "all spectra; global confidence threshold for recall at 5% empirical FDR",
            "recall_interval": "paired within-species spectrum bootstrap, 10000 replicates, seed 42; fixed species",
            "species": results,
        },
    )
    typer.echo(str(out / "summary.json"))


if __name__ == "__main__":
    app()
