"""Compare frozen scorer versions on saved predictions without publishing results."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import typer
from loguru import logger

from alphanovo.tokenizers import Alphabet
from experiments.benchmark.bootstrap_metrics import (
    _alphanovo_inputs,
    _cache_arrays,
    _reduce,
    _row_hash,
    _sha256,
    _species_path,
    _token_rows,
)
from experiments.benchmark.registry import DatasetCell, load_datasets, load_models
from experiments.benchmark.score import hdf_keeps_all_spectra
from experiments.benchmark.score_alphanovo_subset import load_alphabet_contract
from experiments.benchmark.score_cell import _competitor_models, _loader, _prediction_path, _target_hdf
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir
from external_model_evals.external_model_helpers import PreparedGroundTruth, prepare_file_pair, prepare_ground_truth

CELLS = ("five_deleaked", "five_leaked", "nine_species")
SCRIPT = Path(__file__).resolve()
WORKSPACE = SCRIPT.parents[2]
DEFAULT_OUTPUT = WORKSPACE / "outputs" / "tokenization_audit" / "results"
app = typer.Typer(add_completion=False)


def _output_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to((WORKSPACE / "outputs").resolve()):
        raise ValueError("audit output must stay inside this repository's outputs directory")
    return resolved


def _write_json(path: Path, payload: object) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _source_identity(source_root: Path) -> dict[str, object]:
    files = {}
    for directory in ("alphanovo", "external_model_evals", "experiments/benchmark"):
        for current, subdirectories, names in os.walk(source_root / directory):
            subdirectories[:] = sorted(
                name for name in subdirectories if name not in {"envs", "__pycache__"} and not name.startswith(".")
            )
            for name in sorted(names):
                path = Path(current) / name
                if path.suffix in {".py", ".yaml"}:
                    files[path.relative_to(source_root).as_posix()] = _sha256(path)
    if not files:
        raise ValueError(f"no scoring source files found at {source_root}")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"root": str(source_root), "sha256": digest, "files": files}


def _tasks(source_root: Path) -> list[tuple[str, str, Path]]:
    cells = load_datasets(source_root / "experiments/benchmark/config/datasets.yaml")
    tasks = []
    for cell_key in CELLS:
        mgfs = sorted(Path(cells[cell_key].mgf_dir).glob("*.mgf"))
        species = [normalize_species(path.name) for path in mgfs]
        if not mgfs or len(set(species)) != len(species):
            raise ValueError(f"{cell_key}: missing MGF files or duplicate species")
        tasks.extend((cell_key, name, path) for name, path in zip(species, mgfs, strict=True))
    return tasks


def _target_identity(prepared: PreparedGroundTruth) -> str:
    payload = {
        "source_rows": prepared.retained_source_rows.tolist(),
        "sequence": prepared.sequence,
        "mods": prepared.mods,
        "mod_sites": prepared.mod_sites,
        "charge": prepared.charge.tolist(),
        "precursor_mz": prepared.precursor_mz.tolist(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _pair_arrays(pair: Any) -> tuple[dict[str, np.ndarray], str]:
    if isinstance(pair, tuple):
        predictions, targets, _mz, _charge, confidence = pair
        alphabet = Alphabet()
    else:
        predictions, targets, confidence = pair.predictions, pair.targets, pair.confidence
        alphabet = pair.alphabet
    target_rows = _token_rows(alphabet, targets)
    return _cache_arrays(predictions, target_rows, confidence, alphabet), _row_hash(alphabet, target_rows)


def _statistics(arrays: dict[str, np.ndarray]) -> dict[str, object]:
    count = len(arrays["pep_match"])
    if count == 0 or any(len(values) != count for values in arrays.values()):
        raise ValueError("statistics require nonempty aligned arrays")
    confidence = arrays.get("confidence")
    return {
        "n_spectra": count,
        "correct": int(arrays["pep_match"].sum()),
        "emitted": int(arrays["pred_nonempty"].sum()),
        "confidence_available": confidence is not None,
        "finite_confidence": 0 if confidence is None else int(np.isfinite(confidence).sum()),
        "ranked_confidence": 0 if confidence is None else int((~np.isnan(confidence)).sum()),
        "metrics": _reduce(arrays, np.ones(count, dtype=np.int64)),
    }


def _score_predictions(  # noqa: PLR0913
    cell: DatasetCell,
    species: str,
    mgf: Path,
    prepared: PreparedGroundTruth,
    out: Path,
    *,
    include_legacy_alphanovo: bool = False,
) -> dict:
    models = load_models(Path("experiments/benchmark/config/models.yaml"))
    root = bench_root("20260628")
    results = {}
    missing = []
    selected = _competitor_models(models, cell.key)
    if include_legacy_alphanovo:
        selected.append(models["AlphaNovo"])
    for model in selected:
        contract_identity = {}
        pred_dir = prediction_dir(root, model.name, cell.key)
        if model.kind == "alphanovo":
            species_dir = _species_path(
                [path for path in pred_dir.iterdir() if path.is_dir()], species, "AlphaNovo predictions"
            )
            prediction = species_dir / f"{species_dir.name}_predictions.csv"
        else:
            prediction = _prediction_path(model, pred_dir, species)
        if prediction is None:
            missing.append(model.name)
            continue
        started = time.perf_counter()
        digest = _sha256(prediction)
        if model.kind == "alphanovo":
            contract = Path(model.alphabet_contract_for(cell.key))
            contract_digest = _sha256(contract)
            alphabet = load_alphabet_contract(contract)
            predictions, targets, confidence = _alphanovo_inputs(prediction, _target_hdf(cell, species))
            target_rows = _token_rows(alphabet, targets)
            arrays = _cache_arrays(predictions, target_rows, confidence, alphabet)
            target_hash = _row_hash(alphabet, target_rows)
            if _sha256(contract) != contract_digest:
                raise ValueError("legacy AlphaNovo alphabet contract changed during scoring")
            contract_identity = {"alphabet_contract_sha256": contract_digest, "alphabet_contract": str(contract)}
        else:
            pair = prepare_file_pair(str(prediction), str(mgf), _loader(model), prepared=prepared)
            arrays, target_hash = _pair_arrays(pair)
        if len(arrays["pep_match"]) != len(prepared.sequence):
            raise ValueError(f"{model.name}: scoring changed the HDF denominator")
        with (out / f"{model.name}.npz").open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        if _sha256(prediction) != digest:
            raise ValueError(f"prediction changed during scoring: {prediction}")
        results[model.name] = {
            **_statistics(arrays),
            "prediction": str(prediction.resolve()),
            "prediction_sha256": digest,
            "array_sha256": _sha256(out / f"{model.name}.npz"),
            "target_mass_sha256": target_hash,
            "seconds": time.perf_counter() - started,
            **contract_identity,
        }
        logger.info(f"{cell.key}/{species}/{model.name}: {results[model.name]['seconds']:.1f}s")
    if not results:
        raise ValueError(f"{cell.key}/{species}: no saved predictions")
    return {"models": results, "missing_models": missing}


@app.command()
def evaluate_species(
    task_index: int,
    output_root: Path,
    source_root: Path,
    *,
    include_legacy_alphanovo: bool = False,
) -> None:
    """Evaluate one species with imports resolved from the selected snapshot."""
    source_root = source_root.resolve()
    if not Path(sys.modules[prepare_file_pair.__module__].__file__).resolve().is_relative_to(source_root):
        raise ValueError("scorer imports did not resolve inside the requested source snapshot")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) * 2)
    cell_key, species, mgf = _tasks(source_root)[task_index]
    cell = load_datasets(source_root / "experiments/benchmark/config/datasets.yaml")[cell_key]
    hdf = _target_hdf(cell, species)
    out = _output_path(output_root)
    out.mkdir(parents=True, exist_ok=False)
    logger.add(out / "score.log")
    started = time.perf_counter()
    source = _source_identity(source_root)
    driver_sha256 = _sha256(SCRIPT)
    input_hashes = {"mgf_sha256": _sha256(mgf), "hdf_sha256": _sha256(hdf)}
    prepared = prepare_ground_truth(str(mgf), target_hdf=hdf, accept_malformed_pyroglu=hdf_keeps_all_spectra(cell))
    with h5py.File(hdf, "r") as handle:
        n_hdf = len(handle["library/precursor_df/sequence"])
    if len(prepared.sequence) != n_hdf:
        raise ValueError("prepared targets do not match the HDF denominator")
    scores = _score_predictions(cell, species, mgf, prepared, out, include_legacy_alphanovo=include_legacy_alphanovo)
    if input_hashes != {"mgf_sha256": _sha256(mgf), "hdf_sha256": _sha256(hdf)}:
        raise ValueError("ground-truth inputs changed during scoring")
    if source != _source_identity(source_root):
        raise ValueError("scoring source changed during the audit")
    if _sha256(SCRIPT) != driver_sha256:
        raise ValueError("audit driver changed during scoring")
    _write_json(
        out / "summary.json",
        {
            "dataset": cell_key,
            "species": species,
            "n_spectra": n_hdf,
            "mgf": str(mgf.resolve()),
            "hdf": str(hdf.resolve()),
            **input_hashes,
            "target_rows_sha256": _target_identity(prepared),
            "source": source,
            "driver_sha256": driver_sha256,
            "seconds": time.perf_counter() - started,
            **scores,
        },
    )


def _validate_pair(before: dict, after: dict) -> None:
    for key in ("dataset", "species", "n_spectra", "mgf_sha256", "hdf_sha256", "target_rows_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"before/after identity mismatch: {key}")
    if set(before["models"]) != set(after["models"]) or before["missing_models"] != after["missing_models"]:
        raise ValueError("before/after model coverage differs")
    for name, old in before["models"].items():
        new = after["models"][name]
        for key in ("prediction_sha256", "n_spectra", "confidence_available"):
            if old[key] != new[key]:
                raise ValueError(f"{name}: before/after identity mismatch: {key}")


def _compare_arrays(old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> dict[str, int]:
    if len(old["pep_match"]) != len(new["pep_match"]):
        raise ValueError("before/after spectrum counts differ")
    if ("confidence" in old) != ("confidence" in new):
        raise ValueError("before/after confidence availability differs")
    recovered_confidence = 0
    if "confidence" in old:
        was_scored = ~np.isnan(old["confidence"])
        now_scored = ~np.isnan(new["confidence"])
        if not np.array_equal(old["confidence"][was_scored], new["confidence"][was_scored]):
            raise ValueError("previously ranked confidence values changed or disappeared")
        recovered_confidence = int((~was_scored & now_scored).sum())
    before_correct = old["pep_match"].astype(bool)
    after_correct = new["pep_match"].astype(bool)
    return {
        "recovered_confidence": recovered_confidence,
        "gained_correct": int((~before_correct & after_correct).sum()),
        "lost_correct": int((before_correct & ~after_correct).sum()),
        "changed_emission": int((old["pred_nonempty"] != new["pred_nonempty"]).sum()),
        "changed_aa_matches": int((old["aa_matches"] != new["aa_matches"]).sum()),
        "changed_target_lengths": int((old["aa_target"] != new["aa_target"]).sum()),
    }


def _compare(out: Path) -> dict:
    before = json.loads((out / "before/summary.json").read_text())
    after = json.loads((out / "after/summary.json").read_text())
    _validate_pair(before, after)
    comparisons = []
    for model, old in before["models"].items():
        new = after["models"][model]
        with np.load(out / "before" / f"{model}.npz") as left, np.load(out / "after" / f"{model}.npz") as right:
            counts = _compare_arrays(dict(left), dict(right))
        if old["metrics"].keys() != new["metrics"].keys():
            raise ValueError(f"{model}: before/after metric availability differs")
        comparisons.append(
            {
                "model": model,
                "before_emitted": old["emitted"],
                "after_emitted": new["emitted"],
                "before_finite_confidence": old["finite_confidence"],
                "after_finite_confidence": new["finite_confidence"],
                "target_masses_changed": old["target_mass_sha256"] != new["target_mass_sha256"],
                **counts,
                "metrics": {
                    metric: {"before": value, "after": new["metrics"][metric], "delta": new["metrics"][metric] - value}
                    for metric, value in old["metrics"].items()
                },
            }
        )
    result = {
        **{key: before[key] for key in ("dataset", "species", "n_spectra", "target_rows_sha256")},
        "before_source_sha256": before["source"]["sha256"],
        "after_source_sha256": after["source"]["sha256"],
        "missing_models": before["missing_models"],
        "comparisons": comparisons,
        "control": "AlphaNovo saved token predictions do not use competitor tokenization and were not rerun.",
    }
    _write_json(out / "comparison.json", result)
    pd.DataFrame(_metric_rows([result])).to_csv(out / "comparison.csv", index=False, mode="x")
    return result


@app.command()
def run_species(
    task_index: int,
    before_root: Path = WORKSPACE / "outputs/tokenization_audit/before",
    after_root: Path = WORKSPACE,
    output_root: Path = DEFAULT_OUTPUT,
    timeout_seconds: int = 1700,
) -> None:
    """Run both frozen scorers on one registered species and compare their outputs."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    tasks = _tasks(after_root.resolve())
    if not 0 <= task_index < len(tasks):
        raise ValueError(f"task_index must be between zero and {len(tasks) - 1}")
    cell, species, _mgf = tasks[task_index]
    out = _output_path(output_root) / cell / species
    out.mkdir(parents=True, exist_ok=False)
    runner = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name='__main__')"
    for version, source in (("before", before_root.resolve()), ("after", after_root.resolve())):
        command = [
            sys.executable,
            "-B",
            "-c",
            runner,
            str(source),
            str(SCRIPT),
            "evaluate-species",
            str(task_index),
            str(out / version),
            str(source),
        ]
        env = {**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}
        with (out / f"{version}.log").open("x") as log:
            subprocess.run(  # noqa: S603 - Explicit source snapshots run without a shell.
                command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout_seconds
            )
    result = _compare(out)
    typer.echo(f"{cell}/{species}: compared {len(result['comparisons'])} models; {out / 'comparison.csv'}")


def _metric_rows(results: list[dict]) -> list[dict]:
    rows = []
    identities = set()
    for result in results:
        for comparison in result["comparisons"]:
            identity = (result["dataset"], result["species"], comparison["model"])
            if identity in identities:
                raise ValueError(f"duplicate species/model result: {identity}")
            identities.add(identity)
            for metric, values in comparison["metrics"].items():
                rows.append(
                    {
                        "dataset": result["dataset"],
                        "species": result["species"],
                        "model": comparison["model"],
                        "n_spectra": result["n_spectra"],
                        "metric": metric,
                        **values,
                        **{
                            key: comparison[key]
                            for key in (
                                "gained_correct",
                                "lost_correct",
                                "before_emitted",
                                "after_emitted",
                                "recovered_confidence",
                            )
                        },
                    }
                )
    return rows


def _macro_summary(results: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(_metric_rows(results))
    return frame.groupby(["dataset", "model", "metric"], sort=True, as_index=False).agg(
        before=("before", "mean"),
        after=("after", "mean"),
        delta=("delta", "mean"),
        n_species=("species", "nunique"),
        n_spectra=("n_spectra", "sum"),
        gained_correct=("gained_correct", "sum"),
        lost_correct=("lost_correct", "sum"),
        before_emitted=("before_emitted", "sum"),
        after_emitted=("after_emitted", "sum"),
        recovered_confidence=("recovered_confidence", "sum"),
    )


@app.command()
def aggregate(output_root: Path = DEFAULT_OUTPUT, source_root: Path = WORKSPACE) -> None:
    """Aggregate complete species comparisons with equal weight per species."""
    out = _output_path(output_root)
    results = [
        json.loads((out / cell / species / "comparison.json").read_text())
        for cell, species, _mgf in _tasks(source_root.resolve())
    ]
    for key in ("before_source_sha256", "after_source_sha256"):
        if len({result[key] for result in results}) != 1:
            raise ValueError(f"species comparisons use different source snapshots: {key}")
    if any(result["missing_models"] for result in results):
        raise ValueError("cannot aggregate an audit with missing applicable model predictions")
    _macro_summary(results).to_csv(out / "macro_summary.csv", index=False, mode="x")
    pd.DataFrame(_metric_rows(results)).to_csv(out / "species_summary.csv", index=False, mode="x")
    _write_json(out / "summary.json", {"aggregation": "equal-weight species mean", "species": results})
    typer.echo(str(out / "macro_summary.csv"))


if __name__ == "__main__":
    app()
