"""Immutable-input repair campaigns with a single, aggregate four-GPU SLURM gate.

Order: freeze-source, stage, plan, submit, status. Plans never discover cohorts from
predictions. A failed native process remains unavailable and is never scored.
"""

import fcntl
import json
import os
import re
import shlex
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import typer

from experiments.benchmark.artifacts import file_identity, source_identity, temporary_path_alias
from experiments.benchmark.instanovo_knapsack import PROFILES, load_cache
from experiments.benchmark.models.alphanovo_runner import _build_alphanovo_cmd
from experiments.benchmark.models.competitor_runner import MANIFEST, build_run_command, output_ext
from experiments.benchmark.refinenovo_native import load_artifact
from experiments.benchmark.registry import DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.specialist_baselines import load_acquisition
from experiments.benchmark.staging import count_mgf_spectra
from experiments.benchmark.validate_cells import assert_aligned
from experiments.immunopeptidomics.shared import external_to_predictions as external
from experiments.immunopeptidomics.shared import hla_baselines
from experiments.immunopeptidomics.shared.hdf_to_mgf import export
from experiments.immunopeptidomics.shared.input_evidence import (
    file_identity as input_identity,
)
from experiments.immunopeptidomics.shared.input_evidence import (
    freeze_cohort,
    input_inventory,
    inventory_keys,
    load_cohort,
    require_reference_inputs,
)

app = typer.Typer(help=__doc__, no_args_is_help=True, add_completion=False)
ROOT = Path(__file__).resolve().parents[2]
MODULE = "experiments.benchmark.repair_campaign"
HLA_MODELS = {
    "alphanovo": "AlphaNovo",
    "casanovo": "Casanovo",
    "instanovo": "InstaNovo",
    "instanovoplus": "InstaNovo+",
    "modanovo": "ModaNovo",
    "primenovo": "PiPrimeNovo",
    "rnova": "RNoVA",
    **hla_baselines.REGISTRY_NAME,
}
TERMINAL_STATES = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, data: dict, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    else:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("x") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)


def _run(argv: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(argv, cwd=cwd, text=True).strip()  # noqa: S603 - explicit administrative argv


def _safe(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", value):
        raise ValueError(f"unsafe identifier: {value!r}")
    return value


def _copy(source: Path, target: Path) -> None:
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    # Never hardlink inputs: changing a campaign must not mutate a historical input.
    subprocess.run(["cp", "--reflink=auto", "--preserve=mode,timestamps", str(source), str(target)], check=True)  # noqa: S603, S607 - fixed copy command, no shell


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@app.command("freeze-source")
def freeze_source(  # noqa: C901 - source snapshot and native bindings form one immutable transaction
    campaign: Path = typer.Option(...),
    source: Path = typer.Option(ROOT),
    rnova_runtime: Path | None = typer.Option(
        None,
        exists=True,
        file_okay=False,
        help="Prepared RNoVA environment with author tree and fresh runtime manifest.",
    ),
) -> None:
    """Copy current tracked/new source bytes, retaining existing read-only author runtimes.

    This includes uncommitted repairs in a private Git commit. Ignored author source and
    environments are referenced, not installed or modified. Training checkpoints
    are never copied into, or changed by, the source freeze.
    """
    campaign = campaign.resolve()
    source = source.resolve(strict=True)
    destination = campaign / "source"
    destination.mkdir(parents=True, exist_ok=False)
    names = (
        subprocess.check_output(  # noqa: S603 - inspect the explicitly selected repository
            ["git", "-C", str(source), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]  # noqa: S607
        )
        .decode()
        .split("\0")
    )
    for name in names:
        if name and (source / name).is_file():
            _copy(source / name, destination / name)
    # Relative imports/runners keep their established author workspace layout.
    for relative in (".venv", "outputs/specialist_baselines"):
        original = source / relative
        target = destination / relative
        if original.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(original.resolve(), target_is_directory=True)
    if rnova_runtime is not None:
        prepared = rnova_runtime.resolve(strict=True)
        native = destination / "experiments/benchmark/envs/rnova"
        native.mkdir(parents=True, exist_ok=True)
        (native / "RNovA").symlink_to(prepared / "RNovA", target_is_directory=True)
        for name in ("runtime_manifest.json", "source_preparation.json"):
            _copy(prepared / name, native / name)
    original_envs = source / MANIFEST.parent
    for directory, subdirs, files in os.walk(original_envs):
        for name in [*subdirs, *files]:
            original = Path(directory) / name
            target = destination / original.relative_to(source)
            if target.exists() or target.is_symlink():
                if target.is_symlink() and name in subdirs:
                    subdirs.remove(name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(original.resolve(), target_is_directory=original.is_dir())
            if name in subdirs:
                subdirs.remove(name)
    subprocess.run(["git", "init", "--quiet", str(destination)], check=True)  # noqa: S603, S607 - private snapshot repository
    subprocess.run(["git", "-C", str(destination), "add", "--all"], check=True)  # noqa: S603, S607
    subprocess.run(  # noqa: S603 - commit only the private snapshot
        [  # noqa: S607 - use the cluster Git installation
            "git",
            "-C",
            str(destination),
            "-c",
            "user.name=Repair campaign",
            "-c",
            "user.email=repair-campaign@localhost",
            "commit",
            "--quiet",
            "-m",
            "chore: freeze repair campaign source",
        ],
        check=True,
    )
    _write(campaign / "source.json", {"origin": source_identity(source), "snapshot": source_identity(destination)})
    typer.echo(f"Frozen code: {destination}\nRun subsequent commands from this directory with uv run --no-sync.")


def _resolve_model(model: ModelSpec, cell: str) -> ModelSpec:
    checkpoint = model.checkpoint_for(cell)
    if checkpoint and not Path(checkpoint).is_absolute():
        bases = {
            "RefineNovo": ROOT / "experiments/benchmark/envs/ctc/denovo/RefineNovo",
            "ContraNovo": ROOT / "experiments/benchmark/envs/contranovo/src",
        }
        checkpoint = str((bases.get(model.name, ROOT) / checkpoint).resolve())
    return replace(
        model,
        checkpoint=checkpoint,
        checkpoint_overrides=(),
        auxiliary_checkpoints=tuple((name, str((ROOT / path).resolve())) for name, path in model.auxiliary_checkpoints),
    )


def _knapsack_checkpoint(model: ModelSpec) -> Path:
    if model.name not in PROFILES or model.env != "instanovo":
        raise ValueError(f"native knapsack cache is unsupported for {model.name}")
    runner = {"InstaNovo": "instanovo", "InstaNovo+": "instanovo-plus", "InstaNovo-P": "instanovo-p"}[model.name]
    expected = f"bash experiments/benchmark/model_runners/{runner}/run.sh {{mgf}} {{out}} {{ckpt}}"
    if model.name == "InstaNovo+":
        expected += " {base_ckpt}"
    if model.run_cmd != expected:
        raise ValueError(f"native knapsack cache requires the registered decoder command: {model.name}")
    checkpoint = dict(model.auxiliary_checkpoints).get("base_ckpt") if model.name == "InstaNovo+" else model.checkpoint
    if not checkpoint:
        raise ValueError(f"missing transformer checkpoint for {model.name}")
    return Path(checkpoint).resolve(strict=True)


def _native(
    model: ModelSpec, cell: DatasetCell, run: str, directory: Path, *, dataset: str
) -> tuple[list[str], Path, dict]:
    if model.kind == "competitor":
        output = directory / f"{run}.{output_ext(model)}"
        command = build_run_command(model, cell.mgf_dir / f"{run}.mgf", output)
        checkpoints = [model.checkpoint] if model.checkpoint is not None else []
        if model.score_sub == "rnova":
            checkpoints = [
                str(ROOT / MANIFEST.parent / model.env / "RNovA" / component / "save/rnova.pt")
                for component in ("RNovA_PathSearcher_Inference", "RNovA_SeqFiller_Inference")
            ]
        checkpoints.extend(path for _, path in model.auxiliary_checkpoints)
        spec = {
            "model": model.name,
            "inputs": [str(cell.mgf_dir / f"{run}.mgf")],
            "checkpoints": checkpoints,
            "output": str(output),
            "source_root": str(ROOT),
            "config": {
                "cell": dataset,
                "checkpoint_profile": cell.key,
                "run_cmd": model.run_cmd,
                "environment": model.env,
                "pixi_as_is": model.pixi_as_is,
                "auxiliary_checkpoints": dict(model.auxiliary_checkpoints),
            },
        }
        return command, output, spec
    if model.kind != "alphanovo":
        raise ValueError(f"unsupported native kind: {model.kind}")
    native_cell = replace(cell, hdf_dir=cell.hdf_dir / f"{run}.hdf")
    command = _build_alphanovo_cmd(
        native_cell,
        model.checkpoint,
        directory,
        n_beams=model.n_beams,
        prediction_method=model.prediction_method,
        num_return_sequences=model.num_return_sequences,
        batch_size=model.batch_size,
        source_root=model.source_root_for(cell.key),
        source_revision=model.source_revision_for(cell.key),
        multi_objective=model.uses_multi_objective_for(cell.key),
    )
    output = directory / run / f"{run}_predictions.csv"
    project = Path(model.source_root_for(cell.key) or ROOT)
    alphabet_contract = Path(model.alphabet_contract_for(cell.key))
    spec = {
        "model": model.name,
        "inputs": [str(native_cell.hdf_dir), str(cell.mgf_dir / f"{run}.mgf"), str(alphabet_contract)],
        "checkpoints": [model.checkpoint],
        "output": str(output),
        "source_root": str(project),
        "config": {
            "cell": dataset,
            "checkpoint_profile": cell.key,
            "decoding_argv": command[5:],
            "n_beams": model.n_beams,
            "batch_size": model.batch_size,
            "prediction_method": model.prediction_method,
            "num_return_sequences": model.num_return_sequences,
            "multi_objective": model.uses_multi_objective_for(cell.key),
            "precursor_match_mode": cell.precursor_match_mode,
            "saved_token_contract": str(alphabet_contract),
        },
    }
    return command, output, spec


def _freeze_alpha_source(model: ModelSpec, campaign: Path) -> ModelSpec:
    roots = []
    for cell, source in model.source_root_overrides:
        revision = model.source_revision_for(cell)
        target = campaign / "sources" / f"alphanovo-{revision}"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout", source, str(target)], check=True)  # noqa: S603, S607 - clone the configured author source
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", revision], check=True)  # noqa: S603, S607
            runtime = Path(source) / ".venv"
            if not runtime.is_dir():
                raise FileNotFoundError(f"pinned AlphaNovo runtime missing: {runtime}")
            (target / ".venv").symlink_to(runtime.resolve(), target_is_directory=True)
        if _run(["git", "-C", str(target), "rev-parse", "HEAD"]) != revision:
            raise ValueError(f"wrong frozen AlphaNovo revision: {target}")
        roots.append((cell, str(target)))
    return replace(model, source_root_overrides=tuple(roots))


@app.command()
def stage(  # noqa: C901, PLR0913, PLR0912, PLR0915 - one atomic staging contract across explicit dataset sources
    campaign: Path = typer.Option(...),
    ledger: Path = typer.Option(..., help="One shared ledger for ALL smoke/full campaign roots in this session."),
    hla1_runs: Path = typer.Option(..., exists=True),
    hla2_runs: Path = typer.Option(..., exists=True),
    hla1_gt: Path = typer.Option(..., exists=True),
    hla2_gt: Path = typer.Option(..., exists=True),
    hla1_hdf: Path = typer.Option(..., exists=True),
    hla2_hdf: Path = typer.Option(..., exists=True),
    models_yaml: Path = typer.Option(ROOT / "experiments/benchmark/config/models.yaml"),
    datasets_yaml: Path = typer.Option(ROOT / "experiments/benchmark/config/datasets.yaml"),
) -> None:
    """Stage complete benchmark inputs and declared 31/39-run HLA cohorts, never outputs.

    HLA MGFs are freshly exported from the same HDFs AlphaNovo receives, including
    unlabelled spectra. Missing labelled scans or divergent input opportunity abort staging.
    """
    campaign = campaign.resolve()
    frozen = _json(campaign / "source.json")["snapshot"]
    if Path(frozen["root"]) != ROOT:
        raise ValueError("run stage from the selected campaign/source directory")
    marker = campaign / "staging.started.json"
    _write(marker, {"started_at": _now()})
    models = load_models(models_yaml)
    models = {
        name: replace(
            _resolve_model(model, "__default__"),
            checkpoint_overrides=tuple(
                (key, _resolve_model(model, key).checkpoint) for key, _ in model.checkpoint_overrides
            ),
        )
        for name, model in models.items()
    }
    models["AlphaNovo"] = _freeze_alpha_source(models["AlphaNovo"], campaign)
    for name in ("InstaNovo-P", "PrimeNovo-PTM"):
        load_acquisition(name, Path(_resolve_model(models[name], "ptm_holdout").checkpoint))
    cells = {}
    for key, cell in load_datasets(datasets_yaml).items():
        if not cell.allows_direct_inference:
            continue
        assert_aligned(cell)
        directory = campaign / "inputs" / "benchmark" / key
        for fmt, original in (("mgf", cell.mgf_dir), ("hdf", cell.hdf_dir)):
            files = sorted(original.glob(f"*.{fmt}"))
            if not files:
                raise ValueError(f"no {fmt} inputs for {key}")
            for path in files:
                _copy(path, directory / fmt / path.name)
        staged = replace(cell, mgf_dir=directory / "mgf", hdf_dir=directory / "hdf")
        cells[key] = {
            **asdict(staged),
            "mgf_dir": str(staged.mgf_dir),
            "hdf_dir": str(staged.hdf_dir),
            "reference_repair": str(staged.reference_repair) if staged.reference_repair is not None else None,
        }
    hla = {}
    for key, expected, runs_file, gt, source in (
        ("hla1_pxd6939", 31, hla1_runs, hla1_gt, hla1_hdf),
        ("hla2_pxd6939", 39, hla2_runs, hla2_gt, hla2_hdf),
    ):
        runs = runs_file.read_text().split()
        if len(runs) != expected or len(set(runs)) != expected:
            raise ValueError(f"{key} requires its original {expected} unique declared runs")
        for run in runs:
            _safe(run)
        directory = campaign / "inputs" / key
        _copy(runs_file, directory / "runs.txt")
        _copy(gt, directory / "reference.parquet")
        cohort = directory / "cohort.json"
        freeze_cohort(directory / "reference.parquet", directory / "runs.txt", cohort)
        for run in sorted(runs):
            _copy(source / f"{run}.hdf", directory / "hdf" / f"{run}.hdf")
            export(str(directory / "hdf" / f"{run}.hdf"), str(directory / "mgf" / f"{run}.mgf"))
        inventories = {fmt: input_inventory(directory / fmt, fmt) for fmt in ("mgf", "hdf")}
        if inventory_keys(inventories["mgf"]) != inventory_keys(inventories["hdf"]):
            raise ValueError(f"unequal AlphaNovo/competitor input opportunity for {key}")
        for inventory in inventories.values():
            require_reference_inputs(directory / "reference.parquet", inventory, cohort)
        hla[key] = {"directory": str(directory), "cohort": str(cohort), "inventories": inventories}
    config_root = campaign / "config"
    model_registry = {}
    for name, model in models.items():
        config = {key: value for key, value in asdict(model).items() if key != "name" and value is not None}
        for key in (
            "checkpoint_overrides",
            "source_root_overrides",
            "source_revision_overrides",
            "alphabet_contract_overrides",
            "auxiliary_checkpoints",
        ):
            config[key] = dict(config[key])
        model_registry[name] = config
    _write(config_root / "models.yaml", {"models": model_registry})
    _write(
        config_root / "datasets.yaml",
        {
            "root": str(campaign / "inputs" / "benchmark"),
            "cells": {
                name: {key: value for key, value in cell.items() if key != "key"} for name, cell in cells.items()
            },
        },
    )
    if load_models(config_root / "models.yaml") != models:
        raise ValueError("staged model registry changed model specifications")
    if load_datasets(config_root / "datasets.yaml") != {name: _cell(cell) for name, cell in cells.items()}:
        raise ValueError("staged dataset registry changed input specifications")
    _write(
        campaign / "campaign.json",
        {
            "schema_version": 1,
            "created_at": _now(),
            "root": str(campaign),
            "source": frozen,
            "ledger": str(ledger.resolve()),
            "models": {name: asdict(model) for name, model in models.items()},
            "registries": [
                file_identity(path)
                for path in (
                    models_yaml,
                    datasets_yaml,
                    config_root / "models.yaml",
                    config_root / "datasets.yaml",
                )
            ],
            "config_root": str(config_root),
            "cells": cells,
            "hla": hla,
            "claims": {"training_independence": "unverified"},
        },
    )
    typer.echo(campaign / "campaign.json")


def _cell(data: dict) -> DatasetCell:
    return DatasetCell(
        **{
            **data,
            "mgf_dir": Path(data["mgf_dir"]),
            "hdf_dir": Path(data["hdf_dir"]) if data["hdf_dir"] is not None else None,
            "reference_repair": Path(data["reference_repair"]) if data.get("reference_repair") else None,
        }
    )


def _model(data: dict) -> ModelSpec:
    return ModelSpec(**data)


@app.command()
def plan(  # noqa: C901, PLR0912, PLR0913, PLR0915 - explicit model/dataset/run matrix and CLI controls
    *,
    campaign: Path = typer.Option(...),
    name: str = typer.Option(...),
    scope: str = typer.Option("all", help="all, benchmark, or hla"),
    smoke: bool = typer.Option(False, help="Smallest complete input per model/cell; never truncate cohorts."),  # noqa: FBT003 - Typer option declaration
    model: list[str] = typer.Option(None, help="Exact registry model; repeat to select multiple."),
    knapsack_cache: list[str] = typer.Option(
        None, help="Explicit MODEL=manifest.json native cache; repeat per model. Never read an ambient cache override."
    ),
    rnova_workers: int = typer.Option(4, min=1, help="Independent batch-one stage-five workers per allocated GPU."),
    rnova_chunk_size: int = typer.Option(
        2048, min=1, help="Spectra per RNoVA stage-five chunk; discovery remains whole-input."
    ),
    refinenovo_imputer: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Sealed author imputer manifest; required when selecting RefineNovo."
    ),
) -> None:
    """Freeze exact per-input commands and identities without running inference or SLURM."""
    _safe(name)
    if scope not in {"all", "benchmark", "hla"}:
        raise typer.BadParameter("scope must be all, benchmark, or hla")
    campaign = campaign.resolve()
    state = _json(campaign / "campaign.json")
    controller_snapshot = _json(ROOT.parent / "source.json")["snapshot"]
    if Path(controller_snapshot["root"]) != ROOT:
        raise ValueError("run plan from the selected controller source directory")
    metadata = [
        *state["registries"],
        file_identity(campaign / "campaign.json"),
        file_identity(campaign / "source.json"),
        file_identity(ROOT.parent / "source.json"),
    ]
    selected = set(model or state["models"])
    if selected - state["models"].keys():
        raise typer.BadParameter(f"unknown models: {sorted(selected - state['models'].keys())}")
    imputer = None
    if "RefineNovo" in selected:
        if refinenovo_imputer is None:
            raise typer.BadParameter("RefineNovo requires --refinenovo-imputer from native prepare")
        refinenovo_imputer = refinenovo_imputer.resolve(strict=True)
        imputer = load_artifact(refinenovo_imputer)
    elif refinenovo_imputer is not None:
        raise typer.BadParameter("--refinenovo-imputer requires selecting RefineNovo")
    rnova_preparation = None
    if "RNoVA" in selected:
        rnova_preparation = ROOT / "experiments/benchmark/envs/rnova/source_preparation.json"
    caches = {}
    for selection in knapsack_cache or []:
        registry_name, separator, manifest = selection.partition("=")
        if not separator or not manifest or registry_name not in selected or registry_name not in PROFILES:
            raise typer.BadParameter(f"expected a selected InstaNovo model and explicit MODEL=MANIFEST: {selection}")
        if registry_name in caches:
            raise typer.BadParameter(f"duplicate native cache selection: {registry_name}")
        caches[registry_name] = Path(manifest).resolve(strict=True)
    validated_caches = {}
    used_caches = set()
    destination = campaign / "waves" / name
    destination.mkdir(parents=True, exist_ok=False)
    tasks = []
    checkpoint_cache = {}
    input_cache = {}
    groups = []
    if scope in {"all", "benchmark"}:
        for key, data in state["cells"].items():
            cell = _cell(data)
            groups.append(("benchmark", key, cell, None))
    if scope in {"all", "hla"}:
        for key, entry in state["hla"].items():
            directory = Path(entry["directory"])
            # HLA uses the same checkpoint/decoding profile as the standard joint
            # model, without a false HLA-specific training-independence assertion.
            cell = DatasetCell("five_leaked", "hla", directory / "hdf", directory / "mgf")
            groups.append(("hla", key, cell, entry))
    configs = {}
    for group, key, cell, hla in groups:
        cohort = load_cohort(hla["cohort"]) if hla else None
        runs = cohort["runs"] if cohort else sorted(p.stem for p in cell.mgf_dir.glob("*.mgf"))
        ordered = sorted(runs, key=lambda run: ((cell.mgf_dir / f"{run}.mgf").stat().st_size, run))
        keys = {name: name for name in state["models"]} if group == "benchmark" else HLA_MODELS
        if hla:
            alphabet_contracts: dict[str, str] = {}
            configs[key] = {
                "gt": str(Path(hla["directory"]) / "reference.parquet"),
                "cohort_path": hla["cohort"],
                "mgf_dir": str(cell.mgf_dir),
                "eval_dir": str(destination / "hla" / key / "eval"),
                "pred_dirs": {alias: str(destination / "hla" / key / "predictions" / alias) for alias in HLA_MODELS},
                "native_dirs": {alias: str(destination / "hla" / key / "native" / alias) for alias in HLA_MODELS},
                "alphabet_contracts": alphabet_contracts,
                "inference_inputs": {},
                "checkpoints": {},
                "source_roots": {},
            }
        for alias, registry_name in keys.items():
            if registry_name not in selected:
                continue
            spec = _resolve_model(_model(state["models"][registry_name]), cell.key)
            if hla and spec.kind == "alphanovo":
                contract = spec.alphabet_contract_for(cell.key)
                if contract is None:
                    raise ValueError(f"{spec.name}/{cell.key}: missing saved alphabet contract")
                alphabet_contracts[alias] = contract
            if group == "benchmark" and not spec.applies_to(key):
                continue
            cache = None
            if registry_name in caches:
                checkpoint = _knapsack_checkpoint(spec)
                cache_key = (caches[registry_name], checkpoint, PROFILES[registry_name])
                if cache_key not in validated_caches:
                    validated_caches[cache_key] = load_cache(
                        caches[registry_name],
                        checkpoint=checkpoint,
                        profile=PROFILES[registry_name],
                        runtime=(ROOT / MANIFEST.parent / ".pixi/envs" / spec.env).resolve(strict=True),
                    )
                cache = validated_caches[cache_key]
                used_caches.add(registry_name)
            native_dir = (
                destination / "predictions" / alias / key
                if group == "benchmark"
                else destination / group / key / "native" / alias
            )
            pred_dir = destination / group / key / "predictions" / alias
            manifest_path = pred_dir / "input_manifest.json"
            if hla:
                fmt = "hdf" if spec.kind == "alphanovo" else "mgf"
                _write(
                    manifest_path,
                    {
                        "schema_version": 1,
                        "model": alias,
                        "cohort": input_identity(hla["cohort"]),
                        "reference": cohort["reference"],
                        "inputs": hla["inventories"][fmt],
                        **(
                            {"alphabet_contract": input_identity(alphabet_contracts[alias])}
                            if alias in alphabet_contracts
                            else {}
                        ),
                    },
                )
            for run in ordered[:1] if smoke else ordered:
                command, output, evidence = _native(spec, cell, run, native_dir, dataset=key)
                evidence["inputs"].extend(identity["path"] for identity in metadata)
                if registry_name == "RefineNovo":
                    evidence["inputs"].append(str(refinenovo_imputer))
                    evidence["config"]["refinenovo_imputer"] = {
                        "manifest": file_identity(refinenovo_imputer),
                        "library": imputer["library"],
                    }
                if cache:
                    evidence["inputs"].extend(cache["inputs"])
                    evidence["config"]["native_knapsack"] = {
                        key: cache[key]
                        for key in ("manifest", "knapsack_path", "checkpoint", "profile", "max_isotope_error")
                    }
                if registry_name == "RNoVA":
                    evidence["inputs"].append(str(rnova_preparation))
                    evidence["config"]["native_ngram_support"] = file_identity(rnova_preparation)
                    evidence["config"]["native_execution"] = {
                        "executor": "rnova_packed" if rnova_workers > 1 else "whole",
                        "workers": rnova_workers,
                        "chunk_size": rnova_chunk_size,
                    }
                if hla:
                    config = configs[key]
                    config["inference_inputs"].setdefault(alias, []).append(
                        str((cell.hdf_dir if spec.kind == "alphanovo" else cell.mgf_dir) / f"{run}.{fmt}")
                    )
                    config["checkpoints"][alias] = evidence["checkpoints"]
                    config["source_roots"][alias] = evidence["source_root"]
                dependencies = [Path(path) for path in evidence["checkpoints"]]
                checkpoint_ids = []
                for path in dependencies:
                    if str(path) not in checkpoint_cache:
                        checkpoint_cache[str(path)] = file_identity(path)
                    checkpoint_ids.append(checkpoint_cache[str(path)])
                inputs = []
                for path in evidence["inputs"]:
                    if path not in input_cache:
                        input_cache[path] = file_identity(Path(path))
                    inputs.append(input_cache[path])
                unavailable = None
                if spec.min_spectra is not None and not spec.accepts_spectra(
                    count_mgf_spectra(cell.mgf_dir / f"{run}.mgf")
                ):
                    unavailable = f"below registered minimum {spec.min_spectra} spectra"
                task = {
                    "index": len(tasks),
                    "group": group,
                    "cell": key,
                    "run": run,
                    "model": registry_name,
                    "alias": alias,
                    "command": command,
                    "command_shell": shlex.join(command),
                    "native_output": str(output),
                    "output": str(pred_dir / f"{run}_predictions.csv") if hla else str(output),
                    "native_evidence": evidence,
                    "inputs": inputs,
                    "checkpoints": checkpoint_ids,
                    "metadata": [
                        *metadata,
                        *([file_identity(manifest_path), file_identity(Path(hla["cohort"]))] if hla else []),
                    ],
                    "input_manifest": str(manifest_path) if hla else None,
                    "cohort": hla["cohort"] if hla else None,
                    "unavailable": unavailable,
                    "environment": {
                        "INSTANOVO_SEED": "101",
                        "PIPRIMENOVO_N_BEAMS": str(spec.n_beams or 40),
                        "PIHELIXNOVO2_TMPDIR": str(destination / "work" / str(len(tasks))),
                        "TMPDIR": str(destination / "work" / str(len(tasks))),
                        "XDG_CACHE_HOME": str(destination / "work" / str(len(tasks)) / "cache"),
                        "HF_HOME": str(destination / "work" / str(len(tasks)) / "huggingface"),
                        "MPLCONFIGDIR": str(destination / "work" / str(len(tasks)) / "matplotlib"),
                        "NUMBA_CACHE_DIR": str(destination / "work" / str(len(tasks)) / "numba"),
                        "TORCH_HOME": str(destination / "work" / str(len(tasks)) / "torch"),
                        "CUDA_CACHE_PATH": str(destination / "work" / str(len(tasks)) / "cuda"),
                        "CUPY_CACHE_DIR": str(destination / "work" / str(len(tasks)) / "cupy"),
                        "TRITON_CACHE_DIR": str(destination / "work" / str(len(tasks)) / "triton"),
                        "TORCH_EXTENSIONS_DIR": str(destination / "work" / str(len(tasks)) / "torch_extensions"),
                        "PYTHONPATH": str(ROOT),
                        "UV_NO_SYNC": "1",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "BENCHMARK_CONFIG_ROOT": state["config_root"],
                    },
                    "unset_environment": [
                        "INSTANOVO_PREDICT_BATCH_SIZE",
                        "INSTANOVO_KNAPSACK_PATH",
                        "MODANOVO_PREDICT_BATCH_SIZE",
                        "REFINENOVO_PREDICT_BATCH_SIZE",
                        "REFINENOVO_IMPUTER_LIBRARY",
                        "RNOVA_SEQFILL_PROCS",
                        "RNOVA_CHUNK_SIZE",
                        "ALPHANOVO_HYDRA_ROOT",
                        "UV_PROJECT_ENVIRONMENT",
                    ],
                }
                if registry_name == "RefineNovo":
                    task["environment"]["REFINENOVO_IMPUTER_LIBRARY"] = imputer["library"]["path"]
                    task["unset_environment"].remove("REFINENOVO_IMPUTER_LIBRARY")
                if cache:
                    task["environment"]["INSTANOVO_KNAPSACK_PATH"] = cache["knapsack_path"]
                    task["unset_environment"].remove("INSTANOVO_KNAPSACK_PATH")
                if registry_name == "RNoVA":
                    task["environment"]["RNOVA_SEQFILL_PROCS"] = str(rnova_workers)
                    task["environment"]["RNOVA_CHUNK_SIZE"] = str(rnova_chunk_size)
                    task["unset_environment"].remove("RNOVA_SEQFILL_PROCS")
                    task["unset_environment"].remove("RNOVA_CHUNK_SIZE")
                tasks.append(task)
                if unavailable:
                    _write(
                        destination / "task_status" / f"{task['index']}.json",
                        {
                            "state": "capability_unavailable",
                            "reason": unavailable,
                            "model": registry_name,
                            "cell": key,
                            "run": run,
                        },
                    )
    if caches.keys() - used_caches:
        raise ValueError(f"native cache selections matched no applicable tasks: {sorted(caches.keys() - used_caches)}")
    if not tasks:
        raise ValueError("empty task selection")
    payload = {
        "schema_version": 1,
        "created_at": _now(),
        "campaign": str(campaign),
        "name": name,
        "smoke": smoke,
        "scope": scope,
        "source": controller_snapshot,
        "staging_source": state["source"],
        "ledger": state["ledger"],
        "tasks": tasks,
        "hla_config": str(destination / "hla_config.json"),
    }
    if configs:
        _write(destination / "hla_config.json", configs)
    _write(destination / "plan.json", payload)
    typer.echo(f"{destination / 'plan.json'}: {len(tasks)} tasks; unavailable tasks remain explicit")


def _normalise(task: dict) -> None:  # noqa: C901 - explicit native schema adapters, not heuristic column selection
    source, output = Path(task["native_output"]), Path(task["output"])
    alias = task["alias"]
    mgf = next(Path(value["path"]) for value in task["inputs"] if value["path"].endswith(".mgf"))
    if alias == "alphanovo":
        _copy(source, output)
        return
    if alias in hla_baselines.REGISTRY_NAME:
        frame = (
            hla_baselines.parse_benchmark_mztab(source, mgf)
            if alias == "adanovo"
            else hla_baselines.parse_benchmark_csv(source, alias, mgf)
        )
        result = external.prediction_frame(frame, "peptide")
    else:
        if alias == "casanovo":
            frame = external.parse_casanovo(str(source))
        elif alias in {"instanovo", "instanovoplus"}:
            frame = external.parse_instanovo(str(source), "predictions", "log_probs", listcol=False)
        elif alias == "modanovo":
            frame = external.parse_modanovo(str(source))
        elif alias == "primenovo":
            frame = external.parse_primenovo(str(source))
        elif alias == "rnova":
            frame = external.parse_rnova(str(source))
        else:
            raise ValueError(f"no HLA adapter for {alias}")
        if "rawbase" in frame and set(frame["rawbase"]) - {task["run"]}:
            raise ValueError("native output names an unexpected input run")
        if "pos" in frame:
            positions = external.mgf_pos_to_specidx(str(mgf))
            if ((frame["pos"] < 0) | (frame["pos"] >= len(positions))).any():
                raise ValueError("native output position outside MGF")
            frame["spec_idx"] = [positions[int(pos)] for pos in frame["pos"]]
        result = external.prediction_frame(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        result.to_csv(handle, index=False)


def _native_membership(plan: Path, payload: dict, native_selection: Path | None) -> tuple[dict | None, set[int]]:
    if payload["smoke"]:
        if native_selection is not None:
            raise ValueError("smoke plans must not use a native selection")
        return None, {task["index"] for task in payload["tasks"]}
    if native_selection is None:
        raise ValueError("full native plans require --native-selection")
    selection_identity = file_identity(native_selection)
    selection = _json(native_selection)
    if selection["campaign"] != payload["campaign"] or str(plan) not in {entry["path"] for entry in selection["plans"]}:
        raise ValueError("full native dispatch requires predeclared selected plan/task membership")
    selected = {entry["task_index"] for entry in selection["selected_tasks"] if entry["plan"] == str(plan)}
    if not selected or not selected <= {task["index"] for task in payload["tasks"]}:
        raise ValueError("full native dispatch requires predeclared selected plan/task membership")
    return selection_identity, selected


@app.command()
def dispatch(  # noqa: C901, PLR0912, PLR0915 - verify and record each atomic execution state transition
    plan: Path = typer.Option(...),
    array_index: int = typer.Option(..., min=0),
    native_selection: Path | None = typer.Option(None, exists=True, dir_okay=False),
) -> None:
    """Execute one planned array item; cannot bypass the shared SLURM submission gate."""
    plan = plan.resolve()
    payload = _json(plan)
    ledger = _json(Path(payload["ledger"]))
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
    submission = next((row for row in ledger["jobs"] if row.get("job_id") == job_id and row["plan"] == str(plan)), None)
    if not job_id or submission is None:
        raise ValueError("dispatch requires an array recorded in the shared campaign ledger")
    if os.environ.get("SLURM_ARRAY_TASK_ID") != str(array_index) or array_index >= len(submission["indices"]):
        raise ValueError("dispatch array index differs from the submitted SLURM array")
    index = submission["indices"][array_index]
    if submission["plan_identity"]["path"] != str(plan):
        raise ValueError("submitted plan path differs from the dispatch plan")
    if index < 0 or index >= len(payload["tasks"]) or index not in submission["indices"]:
        raise ValueError("task index not in submitted selection")
    native_selection = native_selection.resolve(strict=True) if native_selection is not None else None
    selection_identity, selected = _native_membership(plan, payload, native_selection)
    submitted_selection = submission.get("native_selection")
    if "native_selection" not in submission or (
        None if submitted_selection is None else submitted_selection["path"]
    ) != (None if selection_identity is None else selection_identity["path"]):
        raise ValueError("native selection differs from the submitted ledger binding")
    if index not in selected:
        raise ValueError("full native dispatch requires predeclared selected plan/task membership")
    if Path.cwd() != ROOT or Path(payload["source"]["root"]) != ROOT:
        raise ValueError("dispatch must use the selected campaign source directory")
    task = payload["tasks"][index]
    results = plan.parent / "task_status"
    started = {"started_at": _now(), "job_id": job_id, "task": index}
    if selection_identity is not None:
        started["native_selection"] = selection_identity
    _write(results / f"{index}.started.json", started)
    try:
        if task["unavailable"]:
            raise ValueError(task["unavailable"])  # noqa: TRY301 - record every unsuccessful task transition
        Path(task["environment"]["TMPDIR"]).mkdir(parents=True, exist_ok=False)
        for variable in task["unset_environment"]:
            os.environ.pop(variable, None)
        os.environ.update(task["environment"])
        cache = task["native_evidence"]["config"].get("native_knapsack")
        if cache:
            load_cache(
                Path(cache["manifest"]["path"]),
                checkpoint=Path(cache["checkpoint"]["path"]),
                profile=cache["profile"],
                runtime=(ROOT / MANIFEST.parent / ".pixi/envs/instanovo").resolve(strict=True),
            )
        output = Path(task["output"])
        for path in {output, Path(task["native_output"])}:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"fresh output required: {path}")  # noqa: TRY301 - retain failed-task evidence
        Path(task["native_output"]).parent.mkdir(parents=True, exist_ok=True)
        with temporary_path_alias(Path(task["environment"]["TMPDIR"])) as alias:
            environment = os.environ | dict.fromkeys(("TMPDIR", "TMP", "TEMP"), alias)
            _write(
                results / f"{index}.runtime.json",
                {
                    "temporary_directory": task["environment"]["TMPDIR"],
                    "temporary_alias": alias,
                    "environment": {key: environment[key] for key in task["environment"]},
                    "cuda_visible_devices": environment["CUDA_VISIBLE_DEVICES"],
                },
            )
            subprocess.run(task["command"], check=True, cwd=ROOT, env=environment)  # noqa: S603 - execute the selected plan argv
        if not Path(task["native_output"]).is_file():
            raise FileNotFoundError(f"native command produced no output: {task['native_output']}")  # noqa: TRY301
        if task["group"] == "hla":
            manifest = _json(Path(task["input_manifest"]))
            cohort = load_cohort(task["cohort"])
            if task["run"] not in cohort["runs"]:
                raise ValueError("HLA task is outside its declared cohort")  # noqa: TRY301
            recorded = {entry["path"] for entry in manifest["inputs"]["files"]}
            native_inputs = {
                entry["path"] for entry in task["inputs"] if Path(entry["path"]).suffix.lower() in {".mgf", ".hdf"}
            }
            if not native_inputs or not native_inputs & recorded:
                raise ValueError("HLA inference lacks its staged input association")  # noqa: TRY301
            _normalise(task)
        if not output.is_file():
            raise FileNotFoundError(f"task produced no output: {output}")  # noqa: TRY301
        _write(
            results / f"{index}.json",
            {"state": "completed", "finished_at": _now(), "output": str(output)},
        )
    except BaseException as error:
        _write(
            results / f"{index}.json",
            {"state": "unavailable", "finished_at": _now(), "error": f"{type(error).__name__}: {error}"},
        )
        raise


def _refresh(ledger: dict) -> None:
    queue = _run(["squeue", "--noheader", "--user", str(os.getuid()), "--format=%F|%i|%T"])
    for job in ledger["jobs"]:
        if job.get("terminal") or not job.get("job_id"):
            continue
        active = [line for line in queue.splitlines() if job["job_id"] in line.split("|")[:2]]
        job["squeue"] = active
        job["checked_at"] = _now()
        if active:
            continue
        accounting = _run(
            ["sacct", "--noheader", "--parsable2", "--jobs", job["job_id"], "--format=JobIDRaw,State,ExitCode"]
        )
        rows = [line.split("|") for line in accounting.splitlines() if line]
        job["sacct"] = rows
        states = {row[1].split()[0].split("+")[0] for row in rows if "." not in row[0]}
        # Empty accounting is not evidence that a submission finished.
        job["terminal"] = bool(states) and states <= TERMINAL_STATES


@app.command()
def submit(  # noqa: PLR0913 - explicit scheduler resources and immutable plan
    plan: Path = typer.Option(..., exists=True),
    native_selection: Path | None = typer.Option(None, exists=True, dir_okay=False),
    partition: str = typer.Option("p.hpcl93"),
    gres: str = typer.Option("gpu:l40s:1"),
    cpus: int = typer.Option(8, min=1),
    memory_gb: int = typer.Option(64, min=1),
    minutes: int = typer.Option(480, min=1),
    concurrency: int = typer.Option(4, min=1, max=4),
    max_tasks: int = typer.Option(
        500, min=1, max=1000, help="Serial chunk size; repeat submit after each terminal array."
    ),
) -> None:
    """Submit exactly one one-GPU-per-task array, rejecting any active ledger job.

    Default L40S placement is compatible with both Helix author environments. No
    nested submission or automatic retry exists. Repeating submit selects only the
    next never-submitted chunk. Retrying failures requires a fresh named plan.
    """
    plan = plan.resolve()
    payload = _json(plan)
    native_selection = native_selection.resolve(strict=True) if native_selection is not None else None
    selection_identity, selected = _native_membership(plan, payload, native_selection)
    if not re.fullmatch(r"gpu(?::[A-Za-z0-9_.-]+)?:1", gres):
        raise typer.BadParameter("each task must request exactly one GPU")
    if any(task["model"] in {"PiHelixNovo", "PiHelixNovo2"} for task in payload["tasks"]) and (
        partition != "p.hpcl93" or gres != "gpu:l40s:1"
    ):
        raise typer.BadParameter("Helix author environments require p.hpcl93 and gpu:l40s:1 (never Hopper)")
    if not re.fullmatch(r"[A-Za-z0-9_.,-]+", partition):
        raise typer.BadParameter("invalid partition")
    ledger_path = Path(payload["ledger"])
    with _locked(ledger_path.with_suffix(ledger_path.suffix + ".lock")):
        ledger = _json(ledger_path) if ledger_path.exists() else {"schema_version": 1, "jobs": []}
        _refresh(ledger)
        if any(not row.get("terminal", False) for row in ledger["jobs"]):
            _write(ledger_path, ledger, exclusive=False)
            raise ValueError("another ledger submission is active or unresolved; aggregate four-GPU gate is closed")
        # Also catch other campaign roots accidentally using a different ledger.
        active = _run(
            ["squeue", "--noheader", "--user", str(os.getuid()), "--name", "repaircampaign", "--format=%i|%T"]
        )
        if active:
            raise ValueError(f"another repaircampaign array is active: {active}")
        if Path(payload["source"]["root"]) != ROOT:
            raise ValueError("submit must use the selected source directory")
        submitted = {index for row in ledger["jobs"] if row["plan"] == str(plan) for index in row["indices"]}
        remaining = [
            task["index"]
            for task in payload["tasks"]
            if task["index"] in selected and task["index"] not in submitted and task["unavailable"] is None
        ]
        if not remaining:
            raise ValueError("all tasks were submitted; create a fresh plan to retry failures")
        indices = remaining[:max_tasks]
        offset = indices[0]
        logs = plan.parent / "logs" / str(offset)
        logs.mkdir(parents=True, exist_ok=False)
        script = plan.parent / f"array-{offset}.sbatch"
        launch = ["uv", "run", "--no-sync", "python", "-m", MODULE, "dispatch", "--plan", str(plan)]
        if native_selection is not None:
            launch.extend(["--native-selection", str(native_selection)])
        script.write_text(
            "#!/bin/bash\nset -euo pipefail\n"
            "export PYTHONDONTWRITEBYTECODE=1 UV_NO_SYNC=1\n"
            "unset UV_PROJECT_ENVIRONMENT\n"
            f"export OMP_NUM_THREADS={cpus} MKL_NUM_THREADS={cpus}\n"
            f"cd {shlex.quote(str(ROOT))}\n" + shlex.join(launch) + ' --array-index "$SLURM_ARRAY_TASK_ID"\n'
        )
        command = [
            "sbatch",
            "--hold",
            "--parsable",
            "--job-name=repaircampaign",
            f"--array=0-{len(indices) - 1}%{concurrency}",
            "--nodes=1",
            "--ntasks=1",
            f"--gres={gres}",
            f"--partition={partition}",
            f"--cpus-per-task={cpus}",
            f"--mem={memory_gb}G",
            f"--time={minutes}",
            f"--output={logs}/%A_%a.out",
            f"--error={logs}/%A_%a.err",
            str(script),
        ]
        row = {
            "plan": str(plan),
            "plan_identity": file_identity(plan),
            "native_selection": selection_identity,
            "indices": indices,
            "submitted_at": _now(),
            "command": command,
            "state": "submitting",
            "terminal": False,
        }
        ledger["jobs"].append(row)
        _write(ledger_path, ledger, exclusive=False)
        # Persist the submitting record BEFORE sbatch: ambiguous failures close the
        # gate instead of allowing an accidentally duplicated four-GPU array.
        job_id = _run(command).split(";")[0]
        if not job_id.isdigit():
            raise ValueError(f"unrecognised sbatch response; ledger remains closed: {job_id}")
        row.update(job_id=job_id, state="submitted")
        _write(ledger_path, ledger, exclusive=False)
        subprocess.run(["scontrol", "release", job_id], check=True)  # noqa: S603, S607 - release only this recorded submission
    typer.echo(
        f"job={job_id} ledger={ledger_path} array={len(indices)}%{concurrency} never_submitted={len(remaining) - len(indices)}"
    )


@app.command()
def status(ledger: Path = typer.Option(..., exists=True)) -> None:
    """Refresh scheduler accounting and show native failures without converting them to metrics."""
    with _locked(ledger.with_suffix(ledger.suffix + ".lock")):
        data = _json(ledger)
        _refresh(data)
        _write(ledger, data, exclusive=False)
    for row in data["jobs"]:
        directory = Path(row["plan"]).parent / "task_status"
        outcomes = {}
        for index in row["indices"]:
            path = directory / f"{index}.json"
            if not path.is_file():
                continue
            state = _json(path)["state"]
            outcomes[state] = outcomes.get(state, 0) + 1
        typer.echo(
            json.dumps(
                {
                    "job_id": row.get("job_id"),
                    "terminal": row.get("terminal", False),
                    "plan": row["plan"],
                    "outcomes": outcomes,
                    "scheduler": row.get("squeue") or row.get("sacct", []),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    app()
