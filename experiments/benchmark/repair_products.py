"""Regenerate campaign products, without inference, historical prediction promotion, or training claims.

Use ``declare-native --selection-output`` before replacement tasks start; a
successor names its immutable ``--predecessor`` and only fresh replacement plans.
Run ``plan --native-selection S --product-root P`` from frozen postprocessing
source, then consume the selected native tasks with ``run --product-root P`` and
``--phase inventory`` or ``--phase all``. Each phase uses generation-local outputs
and a fresh interpreter with frozen registries. Licensed
binding runtimes are a CPU prerequisite; this coordinator never submits SLURM work.
Publication is deliberately stricter than incremental scoring.
"""

import concurrent.futures
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer
import yaml

from experiments.benchmark import aggregate_suite, bootstrap_metrics, digest_profile, export_psm, report, score_cell
from experiments.benchmark.artifacts import file_identity, source_identity, temporary_path_alias
from experiments.benchmark.gallery_figures import POOLED_REGIME, regime_columns
from experiments.benchmark.parallel_bootstrap import SpectrumBootstrapTask, run_spectrum_bootstrap_tasks
from experiments.benchmark.parallel_hla import HlaEvaluationTask, run_hla_evaluations
from experiments.benchmark.ptm_holdout_bootstrap import write_bootstrap_cell
from experiments.benchmark.registry import CFG, load_datasets, load_models
from experiments.benchmark.score_alphanovo_subset import score_prediction_species
from experiments.benchmark.staging import bench_root, count_mgf_spectra, normalize_species, prediction_dir
from experiments.benchmark.validate_cells import validate_native_method_limitation, validate_publication_cell
from experiments.benchmark.validation_exclusion import (
    filename_belongs_to_excluded_species,
    materialize_validation_input_view,
)
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1_motifs
from experiments.immunopeptidomics.shared.audit_denominators import audit_variant
from experiments.immunopeptidomics.shared.deleak import write_shared_rawbases
from experiments.immunopeptidomics.shared.input_evidence import cohort_labels, load_cohort
from experiments.immunopeptidomics.shared.nmii import NETMHCIIPAN_HOME
from experiments.immunopeptidomics.shared.predictor_envs import NETMHCPAN
from external_model_evals.alphanovo import load_alphabet_contract
from external_model_evals.reference_evidence import reference_repair_dependencies

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
ROOT = Path(__file__).resolve().parents[2]
MODULE = "experiments.benchmark.repair_products"
PHASES = ("inventory", "score", "bootstrap", "hla", "binding", "motifs", "panels", "gate", "export")
ACCEPTED_NATIVE_STATUSES = {"available", "capability_unavailable", "native_method_limited"}
_TEMP_ENVIRONMENT_KEYS = {"TMPDIR", "TMP", "TEMP"}
CLAIMS = {
    "training_independence": "unverified; no AlphaNovo training-lineage evidence",
    "reference_filtering": "reference-only subset; not checkpoint-specific exclusion certification",
    "calibration": "native confidence rankings; no prospective calibration claim",
    "readiness": "not NBT-ready; biological validation and independent evaluation remain unverified",
    "point_estimand": "spectrum_weighted; equal-stratum macro is a separately labelled summary",
    "uncertainty": "paired reference-backbone cluster bootstrap; NaN/nonestimable retained",
    "rnova": "raw stage-five decoding; no final peptide FDR",
    "validation_boundary": "Monodelphis is validation-only and excluded from every benchmark/test result",
    "motifs": "predictor-conditioned plausibility, not correctness; paired populations and exclusions retained",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, payload: object, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _settings(product_root: Path) -> dict:
    """Load the product plan and check its generation-specific configuration."""
    settings = _read(product_root / "plan.json")
    if settings.get("schema_version") != 8:
        raise ValueError("postprocessing plan requires schema 8 with explicit validation-species exclusions")
    campaign = Path(settings["campaign"])
    _product_root(campaign, product_root)
    if settings["product_root"] != str(product_root):
        raise ValueError("product plan belongs to a different generation root")
    if settings["environment"] != _environment(product_root):
        raise ValueError("product environment differs from the declared native scoring context")
    return settings


def _packages() -> list[str]:
    return sorted({f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()})


def _product_root(campaign: Path, product_root: Path) -> None:
    if (
        product_root != product_root.resolve()
        or product_root == campaign
        or not product_root.is_relative_to(campaign)
        or product_root.is_relative_to(campaign / "products")
        or any(
            (parent / "plan.json").exists()
            for parent in product_root.parents
            if parent != campaign and parent.is_relative_to(campaign)
        )
    ):
        raise ValueError("product root must be an independently addressed generation within the campaign")


def _environment(product_root: Path) -> dict[str, str]:
    runtime = product_root / "runtime"
    return {
        "BENCHMARK_CONFIG_ROOT": str(product_root / "config"),
        "BENCHMARK_SUITE_ROOT": str(product_root / "benchmark"),
        "HLA_CAMPAIGN_CONFIG": str(product_root / "config/hla_config.json"),
        "HLA_GT_ALLELE_BINDERS": str(product_root / "binding/hla1/binders.parquet"),
        "HLA_NMII_CORES": str(product_root / "binding/hla2/cores.parquet"),
        "NETMHCIIPAN_HOME": str(Path(NETMHCIIPAN_HOME).resolve()),
        "PYTHONDONTWRITEBYTECODE": "1",
        "UV_NO_SYNC": "1",
        "MPLBACKEND": "Agg",
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
        "TMPDIR": str(runtime / "tmp"),
        "TMP": str(runtime / "tmp"),
        "TEMP": str(runtime / "tmp"),
        "MPLCONFIGDIR": str(runtime / "matplotlib"),
        "XDG_CACHE_HOME": str(runtime / "xdg"),
        "NUMBA_CACHE_DIR": str(runtime / "numba"),
        "DENOVO_SPECTRA_CACHE": str(runtime / "top-beam"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def _command(module: str, *args: object) -> list[str]:
    return [sys.executable, "-m", module, *map(str, args)]


def _execute(command: list[str], directory: Path, *, record_name: str | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if record_name is None:
        record_name = f"{len(list(directory.glob('*.command.json'))):04d}"
    prefix = directory / record_name
    _write(
        prefix.with_suffix(".command.json"),
        {
            "command": command,
            "cwd": str(ROOT),
            "interpreter": file_identity(Path(sys.executable)),
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "BENCHMARK_CONFIG_ROOT",
                    "BENCHMARK_SUITE_ROOT",
                    "HLA_CAMPAIGN_CONFIG",
                    "HLA_GT_ALLELE_BINDERS",
                    "HLA_NMII_CORES",
                    "ALPHANOVO_BENCHMARK_OUTPUT_DIR",
                    "TMPDIR",
                    "TMP",
                    "TEMP",
                    "MPLCONFIGDIR",
                    "XDG_CACHE_HOME",
                    "NUMBA_CACHE_DIR",
                    "DENOVO_SPECTRA_CACHE",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES",
                    "PATH",
                    "PYTHONPATH",
                    "CONDA_PREFIX",
                    "UV_PROJECT_ENVIRONMENT",
                    "MPLBACKEND",
                    "SLURM_CPUS_PER_TASK",
                )
            },
            "started_at": datetime.now(UTC).isoformat(),
        },
    )
    with temporary_path_alias(Path(os.environ["TMPDIR"])) as alias, prefix.with_suffix(".log").open("x") as log:
        environment = os.environ | dict.fromkeys(("TMPDIR", "TMP", "TEMP"), alias)
        _write(
            prefix.with_suffix(".runtime.json"),
            {"temporary_directory": str(Path(os.environ["TMPDIR"]).resolve()), "temporary_alias": alias},
        )
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)  # noqa: S603 - frozen producer argv, no shell
    _write(prefix.with_suffix(".result.json"), {"returncode": result.returncode})
    if result.returncode:
        raise RuntimeError(f"producer failed ({result.returncode}); see {prefix.with_suffix('.log')}")


def _execute_parallel(commands: list[list[str]], directory: Path, workers: int) -> None:
    """Execute disjoint-output commands concurrently with deterministic log names."""
    if workers < 1:
        raise ValueError(f"parallel command workers must be positive, got {workers}")
    if not commands:
        return
    directory.mkdir(parents=True, exist_ok=True)
    start = len(list(directory.glob("*.command.json")))

    def execute(indexed: tuple[int, list[str]]) -> None:
        index, command = indexed
        _execute(command, directory, record_name=f"{start + index:04d}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(commands))) as pool:
        list(pool.map(execute, enumerate(commands)))


def _task_key(task: dict) -> tuple[str, str, str, str]:
    return task["group"], task["cell"], task["model"], task["run"]


def _selection_plans(campaign: Path, replacements: list[Path]) -> dict[Path, dict]:  # noqa: C901, PLR0912 - check one complete plan matrix
    bases = [campaign / "waves" / wave / "plan.json" for wave in ("benchmark-full", "hla-full")]
    paths = [*bases, *replacements]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate native plan")
    plans = {}
    state = _read(campaign / "campaign.json")
    if state["root"] != str(campaign):
        raise ValueError("foreign campaign root")
    for path in paths:
        if path != path.resolve() or path.name != "plan.json" or path.parent.parent != campaign / "waves":
            raise ValueError(f"foreign native plan path: {path}")
        payload = _read(path)
        if (
            payload["schema_version"] != 1
            or payload["campaign"] != str(campaign)
            or payload["name"] != path.parent.name
        ):
            raise ValueError(f"foreign or unsupported native plan: {path}")
        if payload["smoke"]:
            raise ValueError(f"smoke plan forbidden: {path}")
        if payload["hla_config"] != str(path.parent / "hla_config.json"):
            raise ValueError(f"foreign HLA configuration: {path}")
        seen, outputs = set(), set()
        for index, task in enumerate(payload["tasks"]):
            key = _task_key(task)
            if task["index"] != index or key in seen:
                raise ValueError(f"duplicate key or invalid task index: {path}: {key}")
            seen.add(key)
            for name in ("output", "native_output"):
                output = Path(task[name])
                if not output.is_absolute() or not output.resolve().is_relative_to(path.parent):
                    raise ValueError(f"foreign native output path: {output}")
            task_outputs = {task["output"], task["native_output"]}
            if outputs & task_outputs:
                raise ValueError(f"duplicate native task output: {path}:{index}")
            outputs.update(task_outputs)
            if Path(task["environment"]["TMPDIR"]) != path.parent / "work" / str(index):
                raise ValueError(f"foreign native working directory: {path}:{index}")
        if not seen:
            raise ValueError(f"empty native plan: {path}")
        plans[path] = payload
    return plans


def _native_cache_contract(task: dict) -> tuple[dict | None, set[str]]:
    cache = task["native_evidence"]["config"].get("native_knapsack")
    if cache is None:
        return None, set()
    manifest = _read(Path(cache["manifest"]["path"]))
    dependencies = [cache["manifest"], manifest["generation"], *manifest["files"]]
    inputs = {item["path"] for item in task["inputs"]}
    if not {item["path"] for item in dependencies}.issubset(inputs):
        raise ValueError(f"native cache lacks declared input dependencies: {_task_key(task)}")
    return {
        "profile": cache["profile"],
        "checkpoint": cache["checkpoint"]["path"],
        "max_isotope_error": cache["max_isotope_error"],
        "files": sorted(Path(item["path"]).name for item in manifest["files"]),
    }, {item["path"] for item in dependencies}


def _replacement_contract(campaign: Path, original: dict, replacement: dict) -> None:
    for field in ("alias", "cohort", "unavailable"):
        if original[field] != replacement[field]:
            raise ValueError(f"changed native {field}: {_task_key(original)}")
    if [item["path"] for item in original["checkpoints"]] != [item["path"] for item in replacement["checkpoints"]]:
        raise ValueError(f"changed native checkpoints: {_task_key(original)}")
    for field in ("cell", "checkpoint_profile"):
        if original["native_evidence"]["config"][field] != replacement["native_evidence"]["config"][field]:
            raise ValueError(f"changed checkpoint profile: {_task_key(original)}")
    original_cache, cache_inputs = _native_cache_contract(original)
    replacement_cache, _ = _native_cache_contract(replacement)
    if original_cache != replacement_cache:
        raise ValueError(f"changed native knapsack configuration: {_task_key(original)}")
    runtime_fields = {"native_knapsack", "refinenovo_imputer", "native_ngram_support"}
    configs = [
        {key: value for key, value in task["native_evidence"]["config"].items() if key not in runtime_fields}
        for task in (original, replacement)
    ]
    if configs[0] != configs[1]:
        raise ValueError(f"changed native decoding configuration: {_task_key(original)}")
    # Fresh cache generation may move native arrays into a new producer tree;
    # all other scientific inputs retain their declared paths.
    original_metadata = {item["path"] for item in original["metadata"]}
    required = {item["path"] for item in original["inputs"] if item["path"] not in original_metadata | cache_inputs}
    candidate = {item["path"] for item in replacement["inputs"]}
    if not required.issubset(candidate):
        raise ValueError(f"changed native inputs: {_task_key(original)}")
    staged = [
        {item["path"] for item in task["inputs"] if Path(item["path"]).is_relative_to(campaign / "inputs")}
        for task in (original, replacement)
    ]
    if staged[0] != staged[1]:
        raise ValueError(f"changed native input cohort: {_task_key(original)}")


def _selection_entries(campaign: Path, plans: dict[Path, dict]) -> tuple[list[dict], list[dict]]:
    base_paths = [campaign / "waves" / wave / "plan.json" for wave in ("benchmark-full", "hla-full")]
    bases, replacements = {}, {}
    for path, payload in plans.items():
        target = bases if path in base_paths else replacements
        for task in payload["tasks"]:
            key = _task_key(task)
            if key in target:
                raise ValueError(f"duplicate native task key: {key}")
            if path in base_paths and task["group"] != ("benchmark" if path == base_paths[0] else "hla"):
                raise ValueError(f"wrong native base group: {path}")
            target[key] = (path, task)
    groups = {(key[0], key[2]) for key in replacements}
    expected = {key for key in bases if (key[0], key[2]) in groups}
    if replacements.keys() != expected:
        raise ValueError("incomplete model/group replacement or foreign task keys")
    selected, superseded = [], []
    for key, (base_path, original) in bases.items():
        path, task = replacements.get(key, (base_path, original))
        selected.append({"plan": str(path), "task_index": task["index"]})
        if key in replacements:
            _replacement_contract(campaign, original, task)
            superseded.append(
                {
                    "plan": str(base_path),
                    "task_index": original["index"],
                    "replacement_plan": str(path),
                    "replacement_task_index": task["index"],
                }
            )
    return selected, superseded


def _successor_entries(
    campaign: Path, plans: dict[Path, dict], previous: list[dict], replacements: list[Path]
) -> tuple[list[dict], list[dict]]:
    current = {_task_key(plans[Path(entry["plan"])]["tasks"][entry["task_index"]]): entry for entry in previous}
    candidates = {}
    for path in replacements:
        for task in plans[path]["tasks"]:
            key = _task_key(task)
            if key in candidates:
                raise ValueError(f"duplicate native task key in replacement delta: {key}")
            candidates[key] = (path, task)
    groups = {(key[0], key[2]) for key in candidates}
    if candidates.keys() != {key for key in current if (key[0], key[2]) in groups}:
        raise ValueError("incomplete model/group replacement or foreign task keys")
    selected, edges = [], []
    for key, entry in current.items():
        if key not in candidates:
            selected.append(entry)
            continue
        path, task = candidates[key]
        _replacement_contract(campaign, plans[Path(entry["plan"])]["tasks"][entry["task_index"]], task)
        selected.append({"plan": str(path), "task_index": task["index"]})
        edges.append(
            {
                **entry,
                "replacement_plan": str(path),
                "replacement_task_index": task["index"],
            }
        )
    return selected, edges


def _replacement_footprints(path: Path, task: dict) -> list[Path]:
    status = path.parent / "task_status"
    footprints = list(status.glob(f"{task['index']}.*.json"))
    outcome = status / f"{task['index']}.json"
    if outcome.exists() and _read(outcome).get("state") != "capability_unavailable":
        footprints.append(outcome)
    footprints.extend(
        output
        for output in {Path(task["output"]), Path(task["native_output"])}
        if output.exists() or output.is_symlink()
    )
    work = Path(task["environment"]["TMPDIR"])
    if work.exists() or work.is_symlink():
        footprints.append(work)
    return footprints


@app.command("declare-native")
def declare_native(  # noqa: C901, PLR0912 - lineage and pristine-wave checks form one atomic declaration
    campaign: Path = typer.Option(...),
    selection_output: Path = typer.Option(...),
    predecessor: Path | None = typer.Option(None),
    replacement_plan: list[Path] = typer.Option(None, "--replacement-plan"),
) -> None:
    """Declare an immutable complete native selection before its new tasks start.

    Parameters
    ----------
    campaign : Path
        Campaign containing the declared native plans.
    selection_output : Path
        New immutable selection file within the campaign.
    predecessor : Path, optional
        Previously declared selection whose retained tasks keep their bindings.
    replacement_plan : list[Path], optional
        Fresh complete model/group replacement plans, never executed beforehand.
    """
    campaign = campaign.resolve()
    replacements = [path.resolve(strict=True) for path in replacement_plan or []]
    destination = selection_output.absolute()
    if destination.is_symlink() or not destination.resolve().is_relative_to(campaign):
        raise ValueError("native selection must be a new file within its campaign")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    ancestor, prior_plans, predecessor_identity = None, {}, None
    if predecessor is not None:
        predecessor = predecessor.resolve(strict=True)
        predecessor_identity = file_identity(predecessor)
        ancestor, prior_plans = _native_selection(campaign, predecessor)
    bases = {campaign / "waves" / wave / "plan.json" for wave in ("benchmark-full", "hla-full")}
    if len(set(replacements)) != len(replacements) or set(replacements) & (set(prior_plans) | bases):
        raise ValueError("replacement delta must contain fresh, distinct native plans")
    plans = _selection_plans(campaign, [*(path for path in prior_plans if path not in bases), *replacements])
    identities = [file_identity(path) for path in plans]
    if ancestor is None:
        selected, superseded = _selection_entries(campaign, plans)
    else:
        selected, edges = _successor_entries(campaign, plans, ancestor["selected_tasks"], replacements)
        superseded = [*ancestor["superseded_tasks"], *edges]
    _selected_configs(campaign, {"selected_tasks": selected}, plans)
    for path in replacements:
        for task in plans[path]["tasks"]:
            if footprints := _replacement_footprints(path, task):
                raise ValueError(f"replacement already has a start/output footprint: {footprints}")
        allowed = {path, path.parent / "hla_config.json"}
        for task in plans[path]["tasks"]:
            if task["input_manifest"]:
                allowed.add(Path(task["input_manifest"]))
            if task["unavailable"]:
                allowed.add(path.parent / "task_status" / f"{task['index']}.json")
        allowed_directories = {
            parent for item in allowed for parent in item.parents if parent.is_relative_to(path.parent)
        }
        allowed.update(allowed_directories)
        unexpected = [item for item in path.parent.rglob("*") if item not in allowed]
        if unexpected:
            raise ValueError(f"replacement wave already contains execution/output artifacts: {unexpected}")
    _write(
        destination,
        {
            "schema_version": 2,
            "campaign": str(campaign),
            "created_at": datetime.now(UTC).isoformat(),
            "plans": identities,
            "predecessor": predecessor_identity,
            "replacement_plans": [file_identity(path) for path in replacements],
            "selected_tasks": selected,
            "superseded_tasks": superseded,
        },
    )
    typer.echo(destination)


def _selection_lineage(campaign: Path, selection_path: Path) -> list[tuple[dict, dict]]:
    lineage, seen = [], set()
    while True:
        selection_path = selection_path.resolve(strict=True)
        if selection_path in seen:
            raise ValueError("cyclic native selection ancestry")
        seen.add(selection_path)
        if not selection_path.is_relative_to(campaign):
            raise ValueError("foreign native selection ancestry")
        identity = file_identity(selection_path)
        selection = _read(selection_path)
        if selection["schema_version"] not in (1, 2) or selection["campaign"] != str(campaign):
            raise ValueError("invalid native selection")
        declared = datetime.fromisoformat(selection["created_at"])
        if declared.tzinfo is None or declared > datetime.now(UTC):
            raise ValueError("invalid native declaration timestamp")
        if lineage and declared >= datetime.fromisoformat(lineage[-1][1]["created_at"]):
            raise ValueError("native successor must follow its predecessor declaration")
        lineage.append((identity, selection))
        if selection["schema_version"] == 1:
            break
        predecessor = selection["predecessor"]
        if predecessor is None:
            break
        selection_path = Path(predecessor["path"])
    lineage.reverse()
    return lineage


def _native_selection(campaign: Path, selection_path: Path) -> tuple[dict, dict[Path, dict]]:  # noqa: C901, PLR0912 - lineage replay and execution chronology form one gate
    lineage = _selection_lineage(campaign, selection_path)
    base_paths = {campaign / "waves" / wave / "plan.json" for wave in ("benchmark-full", "hla-full")}
    previous, previous_paths = None, set()
    plans = {}
    for _, selection in lineage:
        paths = [Path(item["path"]) for item in selection["plans"]]
        if len(set(paths)) != len(paths) or not base_paths.issubset(paths):
            raise ValueError("native selection must include both base plans exactly once")
        plans = _selection_plans(campaign, [path for path in paths if path not in base_paths])
        if selection["schema_version"] == 1:
            selected, superseded = _selection_entries(campaign, plans)
        else:
            delta = [Path(item["path"]) for item in selection["replacement_plans"]]
            inherited = previous_paths if previous is not None else base_paths
            if len(set(delta)) != len(delta) or set(delta) & inherited or set(paths) != inherited | set(delta):
                raise ValueError("native successor plans differ from ancestor and fresh replacement delta")
            if previous is None:
                selected, superseded = _selection_entries(campaign, plans)
            else:
                selected, edges = _successor_entries(campaign, plans, previous["selected_tasks"], delta)
                superseded = [*previous["superseded_tasks"], *edges]
        if selection["selected_tasks"] != selected or selection["superseded_tasks"] != superseded:
            raise ValueError("native selection differs from complete model/group replacement")
        _selected_configs(campaign, selection, plans)
        previous, previous_paths = selection, set(paths)
    bindings = {identity["path"]: (identity, selection) for identity, selection in lineage}
    for path, payload in plans.items():
        for task in payload["tasks"]:
            start_path = path.parent / "task_status" / f"{task['index']}.started.json"
            if start_path.is_file():
                start = _read(start_path)
                if path in base_paths and "native_selection" not in start:
                    continue
                bound = start.get("native_selection")
                binding = bindings.get(bound["path"]) if isinstance(bound, dict) and "path" in bound else None
                started = datetime.fromisoformat(start["started_at"])
                if (
                    binding is None
                    or {"plan": str(path), "task_index": task["index"]} not in binding[1]["selected_tasks"]
                    or started.tzinfo is None
                    or started <= datetime.fromisoformat(binding[1]["created_at"])
                    or start["task"] != task["index"]
                ):
                    raise ValueError(f"native declaration does not precede selected replacement start: {start_path}")
            elif path not in base_paths and _replacement_footprints(path, task):
                raise ValueError(f"replacement footprint without declared start: {path}:{task['index']}")
    return selection, plans


def _native_method_limitations(
    path: Path | None,
    native_selection: dict,
    selection: dict,
    plans: dict[Path, dict],
) -> dict[tuple[str, int], dict]:
    if path is None:
        return {}
    payload = _read(path.resolve(strict=True))
    if set(payload) != {"schema_version", "policy", "native_selection", "entries"}:
        raise ValueError("native method limitation manifest has an unsupported schema")
    if (
        payload["schema_version"] != 1
        or payload["policy"] != "scientific_native_method_limitations"
        or payload["native_selection"]["path"] != native_selection["path"]
    ):
        raise ValueError("native method limitation manifest does not bind the selected generation")
    selected = {(entry["plan"], entry["task_index"]) for entry in selection["selected_tasks"]}
    limitations = {}
    for entry in payload["entries"]:
        validated = validate_native_method_limitation(entry)
        plan_path = Path(validated["plan"]["path"])
        key = (str(plan_path), validated["task_index"])
        if plan_path not in plans or key not in selected or key in limitations:
            raise ValueError("native method limitation does not name one unique selected task")
        limitations[key] = validated
    if not limitations:
        raise ValueError("native method limitation manifest has no entries")
    return limitations


def _task_outcome(path: Path, task: dict, method_limitation: dict | None = None) -> dict:
    output = Path(task["output"])
    reason = task["unavailable"]
    status = "capability_unavailable" if reason else "missing_native_output"
    failure = path.parent / "task_status" / f"{task['index']}.json"
    outcome = _read(failure) if failure.is_file() else None
    if not reason and outcome is not None and outcome.get("state") in {"unavailable", "failed"}:
        status, reason = "native_failed", outcome.get("error")
    if method_limitation is not None:
        if status != "native_failed":
            raise ValueError("native method limitation does not match a failed native outcome")
        status, reason = "native_method_limited", method_limitation["explanation"]
    if output.exists():
        if task["unavailable"]:
            raise ValueError(f"output exists for unavailable task: {output}")
        if status not in {"native_failed", "native_method_limited"}:
            if outcome is not None and outcome.get("state") == "completed":
                if outcome.get("output") != str(output):
                    raise ValueError(f"native completion names a different output: {failure}")
                status, reason = "available", None
            else:
                status, reason = "incomplete_native_output", "native output has no successful task completion"
    return {
        "wave": f"{task['group']}-full",
        "plan": str(path),
        "task_index": task["index"],
        "model": task["model"],
        "alias": task["alias"],
        "cell": task["cell"],
        "run": task["run"],
        "output": str(output),
        "status": status,
        "reason": reason,
        "task_status": {"identity": file_identity(failure), "outcome": outcome} if outcome is not None else None,
        "method_limitation": method_limitation,
    }


def _native_inventory(settings: dict) -> list[dict]:
    """Validate the complete native selection and its generation-local aliases once."""
    campaign = Path(settings["campaign"])
    product_root = Path(settings["product_root"])
    validation_species = tuple(settings["validation_species"])
    selection_path = Path(settings["native_selection"]["path"])
    selection, plans = _native_selection(campaign, selection_path)
    if settings["prediction_bindings"] != _prediction_bindings(product_root, selection, plans, validation_species):
        raise ValueError("product prediction aliases differ from the declared native selection")
    native_limitations = settings["native_limitations"]
    limitations = _native_method_limitations(
        Path(native_limitations["path"]) if native_limitations is not None else None,
        settings["native_selection"],
        selection,
        plans,
    )
    rows = []
    superseded = {
        (item["replacement_plan"], item["replacement_task_index"]): item for item in selection["superseded_tasks"]
    }
    for entry in selection["selected_tasks"]:
        path = Path(entry["plan"])
        task = plans[path]["tasks"][entry["task_index"]]
        row = _task_outcome(path, task, limitations.get((str(path), task["index"])))
        prior = superseded.get((str(path), task["index"]))
        row["supersedes"] = (
            _task_outcome(Path(prior["plan"]), plans[Path(prior["plan"])]["tasks"][prior["task_index"]])
            if prior
            else None
        )
        row["publication_role"] = (
            "validation_only"
            if row["wave"] == "benchmark-full" and normalize_species(row["run"]) in validation_species
            else "test"
        )
        rows.append(row)
    return rows


def _worker_environment_matches(product_root: Path) -> bool:
    expected = _environment(product_root)
    for key, value in expected.items():
        actual = os.environ.get(key)
        if actual is None:
            return False
        if key in _TEMP_ENVIRONMENT_KEYS:
            if Path(actual).resolve() != Path(value).resolve():
                return False
        elif actual != value:
            return False
    return True


def _registries(product_root: Path) -> tuple[dict, dict, Path]:
    if not _worker_environment_matches(product_root):
        raise ValueError("worker environment differs from product plan; use the run command")
    if CFG.resolve() != (product_root / "config").resolve():
        raise ValueError("registry.CFG must select the derived product registries before imports")
    return load_models(CFG / "models.yaml"), load_datasets(CFG / "datasets.yaml"), bench_root("20260628")


def _selected_datasets(campaign: Path, selection: dict, plans: dict[Path, dict]) -> dict:
    """Select benchmark cells produced by this native matrix and their derived cells."""
    datasets = yaml.safe_load((campaign / "config/datasets.yaml").read_text())
    selected = set()
    for entry in selection["selected_tasks"]:
        task = plans[Path(entry["plan"])]["tasks"][entry["task_index"]]
        if task["group"] == "benchmark":
            selected.add(task["cell"])
    missing = selected - datasets["cells"].keys()
    if missing:
        raise ValueError(f"selected native cells are absent from the dataset registry: {sorted(missing)}")
    datasets["cells"] = {
        key: entry
        for key, entry in datasets["cells"].items()
        if key in selected or (entry.get("execution", "direct") == "derived" and entry["source_cell"] in selected)
    }
    return datasets


def _selected_configs(  # noqa: C901, PLR0912 - reconcile native and scoring paths across explicit dataset contracts
    campaign: Path, selection: dict, plans: dict[Path, dict], product_root: Path | None = None
) -> tuple[dict, dict]:
    models = yaml.safe_load((campaign / "config/models.yaml").read_text())
    datasets = _selected_datasets(campaign, selection, plans)
    for model in models["models"].values():
        model["prediction_dirs"] = {}
    hla = _read(campaign / "waves/hla-full/hla_config.json")
    state = _read(campaign / "campaign.json")
    for cell, entry in hla.items():
        entry["alphabet_contracts"] = {}
        for field in ("inference_inputs", "checkpoints", "source_roots"):
            entry[field] = {}
        staged = state["hla"][cell]
        expected = {
            "gt": str(Path(staged["directory"]) / "reference.parquet"),
            "cohort_path": staged["cohort"],
            "mgf_dir": str(Path(staged["directory"]) / "mgf"),
        }
        if any(entry[field] != value for field, value in expected.items()):
            raise ValueError(f"changed staged HLA reference/cohort contract: {cell}")
    hla_configs = {
        path: _read(Path(payload["hla_config"]))
        for path, payload in plans.items()
        if any(task["group"] == "hla" for task in payload["tasks"])
    }
    directories = {}
    for entry in selection["selected_tasks"]:
        path = Path(entry["plan"])
        task = plans[path]["tasks"][entry["task_index"]]
        key = (task["group"], task["cell"], task["model"])
        if task["group"] == "benchmark":
            directory = path.parent / "predictions" / task["alias"] / task["cell"]
            if not Path(task["output"]).is_relative_to(directory):
                raise ValueError(f"native benchmark output outside model/cell directory: {task['output']}")
            scoring = (
                product_root / "benchmark/predictions" / task["model"] / task["cell"] if product_root else directory
            )
            models["models"][task["model"]].setdefault("prediction_dirs", {})[task["cell"]] = str(scoring)
        else:
            source = hla_configs[path][task["cell"]]
            target = hla[task["cell"]]
            for field in ("gt", "cohort_path", "mgf_dir"):
                if source[field] != target[field]:
                    raise ValueError(f"changed HLA reference/cohort contract: {task['cell']}/{field}")
            directory = Path(source["pred_dirs"][task["alias"]])
            native = Path(source["native_dirs"][task["alias"]])
            if Path(task["output"]).parent != directory or not Path(task["native_output"]).is_relative_to(native):
                raise ValueError(f"native HLA output differs from declared config: {task['output']}")
            target["pred_dirs"][task["alias"]] = str(directory)
            target["native_dirs"][task["alias"]] = str(native)
            for field in ("inference_inputs", "checkpoints", "source_roots"):
                target[field][task["alias"]] = source[field][task["alias"]]
            if task["model"] == "AlphaNovo":
                contract = task["native_evidence"]["config"].get("saved_token_contract")
                if not contract:
                    raise ValueError("selected native AlphaNovo task lacks saved_token_contract")
                if str(Path(contract).resolve()) not in {item["path"] for item in task["inputs"]}:
                    raise ValueError("selected native AlphaNovo task does not bind saved_token_contract")
                if (
                    task["alias"] in target["alphabet_contracts"]
                    and target["alphabet_contracts"][task["alias"]] != contract
                ):
                    raise ValueError("selected HLA native tasks use different alphabet contracts")
                target["alphabet_contracts"][task["alias"]] = contract
            if product_root is not None:
                target["eval_dir"] = str(product_root / "hla" / task["cell"] / "eval")
        if directories.setdefault(key, directory) != directory:
            raise ValueError(f"selected model/cell spans prediction directories: {key}")
    for cell, dataset in datasets["cells"].items():
        if dataset.get("execution", "direct") == "derived":
            for name, model in models["models"].items():
                if product_root is not None:
                    model["prediction_dirs"][cell] = str(product_root / "benchmark/predictions" / name / cell)
    return models, hla


def _normalize_validation_species(species: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    normalized = tuple(normalize_species(name) for name in species)
    if any(not name for name in normalized):
        raise ValueError("validation species must have non-empty canonical names")
    if len(normalized) != len(set(normalized)):
        raise ValueError("duplicate canonical validation species")
    return tuple(sorted(normalized))


def _scoring_registries(  # noqa: PLR0913 - explicit source, generation, selection, and exclusion contracts
    campaign: Path,
    product_root: Path,
    ptm_cell_root: Path | None,
    selection: dict,
    plans: dict[Path, dict],
    validation_species: tuple[str, ...],
) -> list[Path]:
    """Derive explicit prediction and test-only input paths."""
    datasets = _selected_datasets(campaign, selection, plans)
    dependencies = []
    if "ptm_holdout" in datasets["cells"]:
        if ptm_cell_root is None:
            raise ValueError("registered PTM products require --ptm-cell-root with its reference-repair contract")
        manifest = ptm_cell_root.resolve() / "reference_repair.json"
        dependencies = reference_repair_dependencies(manifest)
        datasets["cells"]["ptm_holdout"]["reference_repair"] = str(manifest)
    models, hla = _selected_configs(campaign, selection, plans, product_root)
    for cell, entry in hla.items():
        original_reference = Path(entry["gt"])
        reference = product_root / "references" / cell / original_reference.name
        reference.parent.mkdir(parents=True, exist_ok=False)
        reference.symlink_to(original_reference)
        entry["gt"] = str(reference)

    validation_views = {}
    dataset_root = Path(datasets["root"])
    for cell, dataset in datasets["cells"].items():
        mgf_source = dataset_root / dataset["mgf_dir"]
        if not any(
            filename_belongs_to_excluded_species(path.name, validation_species)
            for path in mgf_source.iterdir()
            if not path.name.startswith(".")
        ):
            continue
        cell_root = product_root / "validation_excluded_inputs" / cell
        mgf_view = materialize_validation_input_view(mgf_source, cell_root / "mgf", validation_species)
        views = {"mgf": mgf_view.as_dict()}
        dataset["mgf_dir"] = str(mgf_view.destination)
        if dataset["hdf_dir"] is not None:
            hdf_source = dataset_root / dataset["hdf_dir"]
            hdf_view = materialize_validation_input_view(hdf_source, cell_root / "hdf", validation_species)
            dataset["hdf_dir"] = str(hdf_view.destination)
            views["hdf"] = hdf_view.as_dict()
        dataset["species_set"] = f"{dataset['species_set']}_test_without_validation"
        validation_views[cell] = views
    if validation_species and not validation_views:
        raise ValueError("validation species are absent from every registered benchmark cell")

    destination = product_root / "config"
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "models.yaml").open("x") as handle:
        yaml.safe_dump(models, handle, sort_keys=False)
    _write(destination / "hla_config.json", hla)
    with (destination / "datasets.yaml").open("x") as handle:
        yaml.safe_dump(datasets, handle, sort_keys=False)
    _write(
        destination / "validation_exclusions.json",
        {
            "policy": "validation_only_excluded_from_all_test_results",
            "species": list(validation_species),
            "cells": validation_views,
        },
    )
    return [
        destination / "models.yaml",
        destination / "datasets.yaml",
        destination / "hla_config.json",
        destination / "validation_exclusions.json",
        *(Path(contract) for entry in hla.values() for contract in entry.get("alphabet_contracts", {}).values()),
        *dependencies,
    ]


def _prediction_bindings(
    product_root: Path,
    selection: dict,
    plans: dict[Path, dict],
    validation_species: tuple[str, ...],
) -> dict[str, str]:
    bindings = {}
    for entry in selection["selected_tasks"]:
        path = Path(entry["plan"])
        task = plans[path]["tasks"][entry["task_index"]]
        if task["group"] != "benchmark" or task["unavailable"] or normalize_species(task["run"]) in validation_species:
            continue
        native_root = path.parent / "predictions" / task["alias"] / task["cell"]
        output = Path(task["output"])
        target = product_root / "benchmark/predictions" / task["model"] / task["cell"] / output.relative_to(native_root)
        bindings[str(target)] = str(output)
    return bindings


def _stage_predictions(bindings: dict[str, str]) -> None:
    """Expose selected prediction files, including outputs still pending."""
    for destination, source in bindings.items():
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(source)


@app.command()
def plan(  # noqa: PLR0913 - explicit scientific inputs and immutable plan assembly
    campaign: Path = typer.Option(...),
    native_selection: Path = typer.Option(...),
    native_limitations: Path | None = typer.Option(
        None,
        exists=True,
        help="Scientific native-method limitations; infrastructure failures remain blocking.",
    ),
    product_root: Path = typer.Option(...),
    ptm_cell_root: Path | None = typer.Option(
        None,
        exists=True,
        help="Required for registered PTM products: original cell with manifest.csv and reference_repair.json.",
    ),
    hla1_reference: Path = typer.Option(..., exists=True, help="Explicit reference-only filtered class-I parquet."),
    hla2_reference: Path = typer.Option(..., exists=True, help="Explicit reference-only filtered class-II parquet."),
    validation_species: list[str] | None = typer.Option(
        None,
        "--validation-species",
        help="Species reserved for validation and excluded from every benchmark/test product.",
    ),
    replicates: int = typer.Option(5000, min=2),
    seed: int = typer.Option(42),
    workers: int = typer.Option(8, min=1),
) -> None:
    """Freeze an independently addressed postprocessing generation.

    Parameters
    ----------
    campaign : Path
        Campaign containing immutable native plans and scientific inputs.
    native_selection : Path
        Explicit native selection, including its declared ancestry.
    native_limitations : Path or None
        Exact failed native tasks accepted only as documented scientific method limitations.
    product_root : Path
        Fresh generation directory within the campaign, outside legacy products.
    ptm_cell_root : Path or None
        Original PTM cell carrying the reference-repair contract, required when PTM is selected.
    hla1_reference, hla2_reference : Path
        Explicit reference-only filtered class-I and class-II tables.
    validation_species : list[str] or None
        Species reserved for validation-only use and excluded from all test inputs,
        prediction aliases, metrics, bootstraps, panels, and publication.
    replicates : int
        Number of registered bootstrap replicates.
    seed : int
        Bootstrap random seed.
    workers : int
        CPU worker count.
    """
    campaign = campaign.resolve()
    product_root = product_root.parent.resolve() / product_root.name
    _product_root(campaign, product_root)
    if product_root.exists() or product_root.is_symlink():
        raise FileExistsError(f"fresh product generation required: {product_root}")
    normalized_validation_species = _normalize_validation_species(validation_species or [])
    native_selection = native_selection.resolve(strict=True)
    selection, native_plans = _native_selection(campaign, native_selection)
    datasets = _selected_datasets(campaign, selection, native_plans)
    if "ptm_holdout" in datasets["cells"]:
        if ptm_cell_root is None:
            raise typer.BadParameter("registered PTM products require --ptm-cell-root")
        ptm_cell_root = ptm_cell_root.resolve(strict=True)
    else:
        ptm_cell_root = None
    native_limitations = native_limitations.resolve(strict=True) if native_limitations is not None else None
    _native_method_limitations(native_limitations, file_identity(native_selection), selection, native_plans)
    producer_record = source_identity(ROOT)
    config = _read(campaign / "waves/hla-full/hla_config.json")
    references = {"hla1_pxd6939": hla1_reference.resolve(), "hla2_pxd6939": hla2_reference.resolve()}
    for key, reference in references.items():
        entry = config[key]
        cohort = load_cohort(entry["cohort_path"])
        expected = 31 if key == "hla1_pxd6939" else 39
        if len(cohort["runs"]) != expected:
            raise ValueError(f"{key} requires exactly {expected} declared runs")
        filtered = cohort_labels(reference, entry["cohort_path"])
        original = pd.read_parquet(entry["gt"])
        candidate = pd.read_parquet(reference)
        if len(filtered) != len(candidate) or candidate.empty or set(candidate.columns) != set(original.columns):
            raise ValueError(f"{reference}: nonempty exact reference-row subset within declared cohort required")
        columns = list(original.columns)
        matched = candidate.merge(
            original[columns].drop_duplicates(), on=columns, how="left", indicator=True, validate="many_to_one"
        )
        if not matched["_merge"].eq("both").all():
            raise ValueError(f"{reference}: changed reference metadata or labels")
    paths = [
        campaign / "campaign.json",
        campaign / "config/models.yaml",
        campaign / "config/datasets.yaml",
        *(Path(identity["path"]) for identity, _ in _selection_lineage(campaign, native_selection)),
        *native_plans,
        campaign / "waves/hla-full/hla_config.json",
        *references.values(),
    ]
    if ptm_cell_root is not None:
        paths.append(ptm_cell_root / "manifest.csv")
    if native_limitations is not None:
        paths.append(native_limitations)
    paths.extend(
        Path(payload["hla_config"])
        for payload in native_plans.values()
        if any(task["group"] == "hla" for task in payload["tasks"])
    )
    paths.append(Path(sys.executable))
    product_root.mkdir(parents=True, exist_ok=False)
    paths.extend(
        _scoring_registries(
            campaign,
            product_root,
            ptm_cell_root,
            selection,
            native_plans,
            normalized_validation_species,
        )
    )
    reference_links = [path for path in (product_root / "references").rglob("*") if path.is_symlink()]
    paths.extend(reference_links)
    payload = {
        "schema_version": 8,
        "source": str(ROOT),
        "source_record": producer_record,
        "campaign": str(campaign),
        "product_root": str(product_root),
        "native_selection": file_identity(native_selection),
        "native_limitations": file_identity(native_limitations) if native_limitations is not None else None,
        "prediction_bindings": _prediction_bindings(
            product_root, selection, native_plans, normalized_validation_species
        ),
        "inputs": [file_identity(path) for path in sorted(set(paths))],
        "producers": [file_identity(Path(__file__))],
        "runtime_paths": [str(NETMHCPAN.parent.resolve()), str(Path(NETMHCIIPAN_HOME).resolve())],
        "packages": _packages(),
        "references": {key: str(path) for key, path in references.items()},
        "ptm_cell_root": str(ptm_cell_root) if ptm_cell_root is not None else None,
        "reference_repair": str(ptm_cell_root / "reference_repair.json") if ptm_cell_root is not None else None,
        "validation_species": list(normalized_validation_species),
        "validation_policy": "validation_only_excluded_from_all_test_results",
        "replicates": replicates,
        "seed": seed,
        "workers": workers,
        "environment": _environment(product_root),
        "phases": PHASES,
        "claims": CLAIMS,
        "commands": {
            phase: _command(MODULE, "worker", "--product-root", product_root, "--phase", phase) for phase in PHASES
        },
        "prerequisites": [
            "Every available native output has a successful task completion; exact scientific method limitations "
            "carry task, input, status, and log records",
            "NetMHCpan and NetMHCIIpan author runtimes and licensed model data for binding phase",
            "Validation-only species are absent from scoring inputs, prediction aliases, test denominators, "
            "bootstrap groups, panels, and publication",
        ],
    }
    _write(product_root / "plan.json", payload)
    typer.echo(product_root / "plan.json")


def _score(campaign: Path, settings: dict, rows: list[dict]) -> None:
    product_root = Path(settings["product_root"])
    models, cells, root = _registries(product_root)
    available = [
        row
        for row in rows
        if row["wave"] == "benchmark-full" and row["status"] == "available" and row["publication_role"] == "test"
    ]
    for cell in cells.values():
        mgfs = sorted(cell.mgf_dir.glob("*.mgf"))
        counts = {normalize_species(path.name): {"retained": count_mgf_spectra(path)} for path in mgfs}
        _write(
            root / "manifests" / cell.key / "metadata.json",
            {
                "outputs": counts,
                "retained": sum(row["retained"] for row in counts.values()),
                "inputs": [file_identity(path) for path in mgfs],
                "claims": CLAIMS,
            },
        )
        score_cell.score_cell(cell.key, workers=settings["workers"])
        for model in models.values():
            selected = [row for row in available if row["cell"] == cell.key and row["model"] == model.name]
            if model.kind != "alphanovo" or not selected:
                continue
            contract = model.alphabet_contract_for(cell.key)
            if contract is None:
                raise ValueError(f"{model.name}/{cell.key}: missing alphabet contract")
            alphabet = load_alphabet_contract(Path(contract))
            hdfs = {normalize_species(path.name): path for path in cell.hdf_dir.glob("*.hdf")}
            for row in selected:
                score_prediction_species(
                    prediction_dir(root, model.name, cell.key)
                    / Path(row["output"]).parent.relative_to(
                        Path(row["plan"]).parent / "predictions" / row["alias"] / cell.key
                    ),
                    hdfs[normalize_species(row["run"])],
                    alphabet,
                    reference_repair=cell.reference_repair,
                )
            aggregate_suite._alphanovo_cell_csv(prediction_dir(root, model.name, cell.key), cell, model)
            export_psm.main(model.name, cell.key)
        digest_profile.main(cell=cell.key, out=root / f"digest_profile_{cell.key}.csv")
    aggregate_suite.main(aggregate_only=True)


def _bootstrap(campaign: Path, settings: dict, rows: list[dict]) -> None:  # noqa: C901 - distinct registered resampling estimands
    models, cells, root = _registries(Path(settings["product_root"]))
    groups = defaultdict(list)
    for row in rows:
        if row["wave"] == "benchmark-full" and row["status"] == "available" and row["publication_role"] == "test":
            groups[(row["cell"], normalize_species(row["run"]))].append(models[row["model"]])
    options = {"num_replicates": settings["replicates"], "seed": settings["seed"], "resampling_unit": "backbone"}
    spectrum_tasks = [
        SpectrumBootstrapTask(
            cell=cells[cell],
            species=species,
            models=tuple(members),
            root=root,
            num_replicates=settings["replicates"],
            seed=settings["seed"],
            resampling_unit="backbone",
        )
        for (cell, species), members in sorted(groups.items())
    ]
    spectrum_results = run_spectrum_bootstrap_tasks(spectrum_tasks, settings["workers"])
    cache_index = {(result.cell_key, result.species): dict(result.model_caches) for result in spectrum_results}
    summaries = [result.summary for result in spectrum_results]
    omitted = []
    for cell in cells.values():
        species = sorted(normalize_species(path.name) for path in cell.mgf_dir.glob("*.mgf"))
        complete = set.intersection(*(set(cache_index.get((cell.key, name), {})) for name in species))
        expected = {model.name for model in models.values() if model.applies_to(cell.key)}
        omitted.append({"cell": cell.key, "macro_unavailable_models": sorted(expected - complete)})
        if complete:
            bootstrap_metrics.bootstrap_macro_group(
                [cache_index[(cell.key, name)][model] for name in species for model in sorted(complete)],
                root / "metrics/bootstrap" / f"{cell.key}_macro",
                replicates=settings["replicates"],
                seed=settings["seed"],
                resampling_unit="backbone",
            )
        if cell.key == "five_deleaked":
            digest = report.load_digest_profile(root, cell.key, expected_mgf_dir=cell.mgf_dir)
            if digest is None:
                raise ValueError("missing matching digest profile")
            for _, members, single in regime_columns(digest, species):
                if single:
                    continue
                eligible = set.intersection(*(set(cache_index.get((cell.key, name), {})) for name in members))
                if eligible:
                    bootstrap_metrics.bootstrap_pooled_group(
                        [cache_index[(cell.key, name)][model] for name in members for model in sorted(eligible)],
                        root / "bootstrap/results/regime" / cell.key / POOLED_REGIME / "bootstrap",
                        regime=POOLED_REGIME,
                        species_order=members,
                        **options,
                    )
    if not summaries:
        raise ValueError("no completed native predictions available for bootstrap")
    pd.concat(summaries, ignore_index=True).to_csv(root / "bootstrap/summary.csv", index=False)
    _write(root / "bootstrap/missing_groups.json", omitted)
    if "ptm_holdout" in cells:
        write_bootstrap_cell(
            root / "metrics/ptm_holdout_bootstrap.parquet",
            root / "psm",
            "ptm_holdout",
            settings["replicates"],
            settings["seed"],
            resampling_unit="backbone",
        )


def _hla(campaign: Path, settings: dict, rows: list[dict]) -> None:
    product_root = Path(settings["product_root"])
    config = _read(product_root / "config/hla_config.json")
    unavailable = []
    evaluations = []
    for key, entry in config.items():
        reference = Path(settings["references"][key])
        target = Path(entry["gt"]).with_name(f"{Path(entry['gt']).stem}_deleaked.parquet")
        if target.exists():
            raise FileExistsError(f"fresh reference output required: {target}")
        shutil.copyfile(reference, target)
        cohort_labels(target, entry["cohort_path"])
        write_shared_rawbases(key)
        for alias, directory in entry["pred_dirs"].items():
            tasks = [row for row in rows if row["wave"] == "hla-full" and row["cell"] == key and row["alias"] == alias]
            expected = 31 if key == "hla1_pxd6939" else 39
            if len(tasks) != expected or any(row["status"] != "available" for row in tasks):
                unavailable.append(
                    {"cell": key, "model": alias, "status": "unavailable", "reason": "incomplete native cohort"}
                )
                continue
            evaluations.extend(
                HlaEvaluationTask(
                    prediction_dir=directory,
                    reference_path=str(reference_path),
                    output_prefix=str(output_dir / f"eval_{alias}"),
                    cohort_path=entry["cohort_path"],
                    alphabet_contract=entry.get("alphabet_contracts", {}).get(alias),
                )
                for reference_path, output_dir in (
                    (Path(entry["gt"]), Path(entry["eval_dir"])),
                    (target, Path(entry["eval_dir"]) / "deleaked"),
                )
            )
    run_hla_evaluations(evaluations, settings["workers"])
    _write(product_root / "hla_unavailable.json", {"models": unavailable, "claims": CLAIMS})


def _binding(settings: dict) -> None:
    product_root = Path(settings["product_root"])
    config = _read(product_root / "config/hla_config.json")
    logs = product_root / "commands/binding"
    for key, kind in (("hla1_pxd6939", "hla1"), ("hla2_pxd6939", "hla2")):
        labels = cohort_labels(config[key]["gt"], config[key]["cohort_path"])
        typing = "hla" if kind == "hla1" else "dr"
        alleles = sorted(
            {allele for value in labels[typing].dropna().astype(str) for allele in value.split(";") if allele}
        )
        directory = product_root / "binding" / kind
        parts = directory / "alleles"
        if kind == "hla1":
            module = "experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders"
            extra, output = [], directory / "binders.parquet"
        else:
            module = "experiments.immunopeptidomics.hla_2.materialize_nmii_cores"
            extra = ["--gt-parquet", config[key]["gt"], "--jobs", "1"]
            output = directory / "cores.parquet"
        if directory.exists():
            raise ValueError(f"fresh binding outputs required: {directory}")
        commands = [_command(module, "build", "--allele", allele, "--out-dir", parts, *extra) for allele in alleles]
        _execute_parallel(commands, logs, settings["workers"])
        _execute(_command(module, "merge", "--in-dir", parts, "--out", output), logs)
        if not output.is_file():
            raise FileNotFoundError(f"binding producer did not create expected output: {output}")


def _motifs(settings: dict) -> None:
    product_root = Path(settings["product_root"])
    config = _read(product_root / "config/hla_config.json")
    for key, kind in (("hla1_pxd6939", "hla1"), ("hla2_pxd6939", "hla2")):
        directory = product_root / "motifs" / kind
        module = (
            f"experiments.immunopeptidomics.{('hla_1' if kind == 'hla1' else 'hla_2')}.make_pxd6939_{kind}_motif_mirror"
        )
        args = ["--cohort", config[key]["cohort_path"], "--out-dir", str(directory), "--deleaked"]
        if kind == "hla1":
            reference = Path(config[key]["gt"]).with_name(f"{Path(config[key]['gt']).stem}_deleaked.parquet")
            lab, _, binders, genotypes = hla1_motifs.load_inputs(
                str(reference), cohort_rawbases=set(load_cohort(config[key]["cohort_path"])["runs"])
            )
            best = hla1_motifs.best_powered_allele(
                lab, binders, genotypes, sorted(allele for allele in set(binders["allele"]) if allele.startswith("B*"))
            )
            args += [
                "--alleles",
                ",".join(dict.fromkeys(("B*15:01", best))),
                "--layout",
                "compact",
                "--width-preset",
                "double",
            ]
        basename = f"pxd6939_{kind}_motif_mirror_deleaked"
        outputs = [directory / f"{basename}.{extension}" for extension in ("pdf", "png")]
        outputs.append(directory / f"{basename}_populations.json")
        command = _command(module, *args)
        if directory.exists():
            raise ValueError(f"fresh motif outputs required: {directory}")
        _execute(command, product_root / "commands/motifs")
        for output in outputs:
            if not output.is_file():
                raise FileNotFoundError(f"motif producer did not create expected output: {output}")


def _panel_commands(campaign: Path, settings: dict, destination: Path) -> list[list[str]]:
    root = bench_root("20260628")
    commands = [
        _command(
            "experiments.benchmark.figures",
            "catalog",
            "--figure-dir",
            destination / "figures",
            "--supplementary-dir",
            destination / "supplementary",
            "--bootstrap-root",
            root / "bootstrap/results/spectrum",
            "--pooled-regime-root",
            root / "bootstrap/results/regime",
            "--workers",
            settings["workers"],
        ),
    ]
    if settings["ptm_cell_root"] is None:
        return commands
    commands.extend(
        [
            _command(
                "experiments.benchmark.ptm_holdout_panels",
                "--cell-root",
                settings["ptm_cell_root"],
                "--out-dir",
                destination / "ptm",
            ),
            _command(
                "experiments.benchmark.ptm_holdout_panels",
                "--cell-root",
                settings["ptm_cell_root"],
                "--out-dir",
                destination / "ptm_all_strata",
                "--min-psms",
                "3",
            ),
        ]
    )
    return commands


def _product_inputs(campaign: Path, settings: dict) -> list[Path]:
    product_root = Path(settings["product_root"])
    root = bench_root("20260628")
    paths = {Path(identity["path"]) for identity in settings["inputs"]}
    for entry in _read(Path(settings["native_selection"]["path"]))["selected_tasks"]:
        status = Path(entry["plan"]).parent / "task_status"
        paths.update(
            path
            for path in status.glob(f"{entry['task_index']}*.json")
            if path.name == f"{entry['task_index']}.json" or path.name.startswith(f"{entry['task_index']}.")
        )
    for directory in (
        root / "psm",
        root / "metrics",
        root / "bootstrap",
        root / "manifests",
        product_root / "binding",
        product_root / "motifs",
    ):
        paths.update(path for path in directory.rglob("*") if path.is_file())
    paths.update(path for path in root.glob("*") if path.is_file())
    paths.add(product_root / "inventory.json")
    config = _read(product_root / "config/hla_config.json")
    for entry in config.values():
        paths.update(path for path in Path(entry["eval_dir"]).rglob("*") if path.is_file())
        paths.update((Path(entry["gt"]), Path(entry["cohort_path"])))
        paths.add(Path(entry["gt"]).with_name(f"{Path(entry['gt']).stem}_deleaked.parquet"))
    return sorted(paths)


def _panels(campaign: Path, settings: dict) -> None:
    product_root = Path(settings["product_root"])
    # These legacy catalogs choose filenames from data. A temporary layout pass
    # discovers that exact output contract; the final pass regenerates the
    # selected outputs. Never adopt pre-existing panels.
    probe = product_root / "layout-discovery"
    final = product_root / "panels"
    if probe.exists() or final.exists():
        raise ValueError("panel phases are immutable; declare a fresh product generation")
    for command in _panel_commands(campaign, settings, probe):
        _execute(command, product_root / "commands/layout-discovery")
    outputs = [final / path.relative_to(probe) for path in probe.rglob("*") if path.is_file()]
    if not outputs:
        raise ValueError("panel catalog produced no outputs")
    for producer in _panel_commands(campaign, settings, final):
        _execute(producer, product_root / "commands/panels")
    actual = {path for path in final.rglob("*") if path.is_file()}
    if actual != set(outputs):
        raise ValueError("catalog output contract changed between discovery and rendering")
    _write(product_root / "panels.json", {"outputs": [str(path) for path in outputs]})


def _validate_validation_boundary(  # noqa: C901, PLR0912 - explicit cross-layer exclusion audit
    settings: dict, cells: dict, root: Path
) -> dict:
    excluded = tuple(settings["validation_species"])
    manifest_path = Path(settings["product_root"]) / "config/validation_exclusions.json"
    manifest = _read(manifest_path)
    if manifest["policy"] != "validation_only_excluded_from_all_test_results" or tuple(manifest["species"]) != excluded:
        raise ValueError("validation exclusion manifest differs from the product plan")
    cell_species = {}
    for key, cell in cells.items():
        species = sorted(normalize_species(path.name) for path in cell.mgf_dir.glob("*.mgf"))
        leaked = sorted(set(species).intersection(excluded))
        if leaked:
            raise ValueError(f"validation-only species remain in {key} scoring inputs: {leaked}")
        cell_species[key] = species
    prediction_root = root / "predictions"
    leaked_predictions = [
        str(path)
        for path in prediction_root.rglob("*")
        if path.is_file()
        and any(
            filename_belongs_to_excluded_species(part, excluded) for part in path.relative_to(prediction_root).parts
        )
    ]
    if leaked_predictions:
        raise ValueError(f"validation-only predictions entered the test product: {leaked_predictions[:5]}")
    master = pd.read_csv(root / "master_table.csv")
    leaked_metrics = sorted(
        {
            normalize_species(species)
            for species in master["species"].dropna().astype(str)
            if normalize_species(species) in excluded
        }
    )
    if leaked_metrics:
        raise ValueError(f"validation-only species entered the master table: {leaked_metrics}")
    leaked_bootstraps = []
    for path in (root / "bootstrap/results").rglob("bootstrap.json"):
        payload = _read(path)
        if normalize_species(payload["species"]) in excluded:
            leaked_bootstraps.append(str(path))
    if leaked_bootstraps:
        raise ValueError(f"validation-only species entered bootstrap products: {leaked_bootstraps[:5]}")
    pooled_members = []
    pooled_identity = None
    if "five_deleaked" in cells:
        digest = report.load_digest_profile(
            root,
            "five_deleaked",
            expected_mgf_dir=cells["five_deleaked"].mgf_dir,
        )
        if digest is None:
            raise ValueError("validation boundary requires a matching digest profile")
        pooled_groups = [
            members for _, members, single in regime_columns(digest, cell_species["five_deleaked"]) if not single
        ]
        if len(pooled_groups) != 1:
            raise ValueError(f"expected one pooled digest regime, got {pooled_groups}")
        pooled_members = pooled_groups[0]
        pooled_path = root / "bootstrap/results/regime" / "five_deleaked" / POOLED_REGIME / "bootstrap.json"
        pooled = _read(pooled_path)
        if pooled["species_order"] != pooled_members:
            raise ValueError(
                f"pooled non-tryptic membership differs from test cohort: {pooled['species_order']} != {pooled_members}"
            )
        if set(pooled_members).intersection(excluded):
            raise ValueError("validation-only species entered the pooled non-tryptic cohort")
        pooled_identity = file_identity(pooled_path)
        pooled_identity["members"] = pooled_members
        pooled_identity["n_spectra"] = pooled["n_spectra"]
    return {
        "policy": manifest["policy"],
        "species": list(excluded),
        "manifest": file_identity(manifest_path),
        "test_species": cell_species,
        "prediction_leaks": [],
        "metric_leaks": [],
        "bootstrap_leaks": [],
        "pooled_non_tryptic": pooled_identity,
    }


def _gate(campaign: Path, settings: dict, rows: list[dict]) -> None:  # noqa: C901 - reconcile each independent evidence layer
    product_root = Path(settings["product_root"])
    models, cells, root = _registries(product_root)
    test_rows = [row for row in rows if row["publication_role"] == "test"]
    validation_rows = [row for row in rows if row["publication_role"] == "validation_only"]
    missing = [row for row in test_rows if row["status"] not in ACCEPTED_NATIVE_STATUSES]
    if missing:
        raise ValueError(
            f"publication blocked: {len(missing)} unavailable native tasks; see inventory.json; no zero imputation"
        )
    if _read(product_root / "hla_unavailable.json")["models"]:
        raise ValueError("publication blocked by unscored HLA model cohorts")
    for cell in cells.values():
        for model in models.values():
            if not model.applies_to(cell.key):
                continue
            tasks = [
                row
                for row in test_rows
                if row["wave"] == "benchmark-full" and row["cell"] == cell.key and row["model"] == model.name
            ]
            if tasks and all(row["status"] in {"capability_unavailable", "native_method_limited"} for row in tasks):
                continue
            pred = prediction_dir(root, model.name, cell.key)
            metrics = (
                pred / f"{cell.key}_alphanovo.csv"
                if model.kind == "alphanovo"
                else root / "metrics" / f"{model.name}_{cell.key}.csv"
            )
            validate_publication_cell(
                model,
                cell,
                pred,
                metrics,
                require_held_out=False,
                method_limitations=[
                    row["method_limitation"] for row in tasks if row["status"] == "native_method_limited"
                ],
            )
            valid, reason = export_psm.psm_artifact_status(root, model, cell, pred)
            if not valid:
                raise ValueError(reason)
    for path in (root / "bootstrap/results").rglob("bootstrap.json"):
        bootstrap_metrics.validate_outputs(path.with_suffix(""))
    for path in (root / "metrics/bootstrap").glob("*_macro.json"):
        bootstrap_metrics.validate_outputs(path.with_suffix(""))
    config = _read(product_root / "config/hla_config.json")
    hla_audits = [audit_variant(key, deleaked=filtered) for key in config for filtered in (False, True)]
    if any(not audit["ok"] for audit in hla_audits):
        raise ValueError(f"HLA generation/denominator audit failed: {hla_audits}")
    outputs = [Path(path) for path in _read(product_root / "panels.json")["outputs"]]
    validation_audit = _validate_validation_boundary(settings, cells, root)
    _write(
        product_root / "publication_gate.json",
        {
            "claims": CLAIMS,
            "inputs": [file_identity(path) for path in _product_inputs(campaign, settings)],
            "capability_unavailable": [row for row in test_rows if row["status"] == "capability_unavailable"],
            "native_method_limitations": [row for row in test_rows if row["status"] == "native_method_limited"],
            "native_selection": settings["native_selection"],
            "native_tasks": test_rows,
            "validation_only_native_tasks": validation_rows,
            "validation_exclusions": validation_audit,
            "hla_audits": hla_audits,
            "panels": [file_identity(path) for path in outputs],
            "status": "scientific_checks_passed",
        },
    )


def _export_artifacts(campaign: Path, settings: dict, benchmark_composite: list[Path]) -> None:
    assert benchmark_composite, "a repair bundle needs benchmark composite outputs"
    assert len({path.parent for path in benchmark_composite}) == 1, "benchmark outputs must share one directory"
    product_root = Path(settings["product_root"])
    gate_path = product_root / "publication_gate.json"
    gate = _read(gate_path)
    sources = [Path(item["path"]) for item in gate["panels"]]
    sources.extend(path for path in (product_root / "motifs").rglob("*") if path.is_file())
    sources = sorted(set(sources))
    for output in [*sources, *benchmark_composite]:
        if not output.is_file():
            raise FileNotFoundError(f"publication requires expected output: {output}")
    destination = (
        benchmark_composite[0].parent / "repair_campaigns" / campaign.name / product_root.relative_to(campaign)
    )
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"fresh publication directory required: {destination}")
    targets = [destination / path.relative_to(product_root) for path in sources]
    producer_map = destination / "producer_map.json"
    command_records = [
        (kind, path)
        for kind in ("panels", "motifs")
        for path in sorted((product_root / "commands" / kind).glob("*.command.json"))
    ]
    if {kind for kind, _ in command_records} != {"panels", "motifs"}:
        raise ValueError("publication requires the executed catalog and motif producer commands")
    for _, path in command_records:
        result = path.with_name(path.name.removesuffix(".command.json") + ".result.json")
        if not result.is_file() or _read(result)["returncode"] != 0:
            raise ValueError(f"publication requires successful producer completion: {path}")
    artifacts = []
    for source, target in zip(sources, targets, strict=True):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        original, destination_identity = file_identity(source), file_identity(target)
        artifacts.append(
            {
                "source": original,
                "destination": destination_identity,
                "relative_path": str(target.relative_to(destination)),
            }
        )
    _write(
        producer_map,
        {
            "campaign": str(campaign),
            "product_root": str(product_root),
            "claims": CLAIMS,
            "bundle_kind": "linked reproduction bundle; external input paths are recorded, not included",
            "artifacts": artifacts,
            "required_inputs": gate["inputs"],
            "native_selection": gate["native_selection"],
            "native_tasks": gate["native_tasks"],
            "validation_exclusions": gate["validation_exclusions"],
            "source": settings["source"],
            "producers": settings["producers"],
            "environment": settings["environment"],
            "packages": settings["packages"],
            "render_commands": [
                {
                    "execution": _read(path),
                    "original_output_root": str(product_root / kind),
                    "relative_output_root": kind,
                }
                for kind, path in command_records
            ],
            "regeneration_command": _command(
                MODULE, "reproduce", "--bundle", producer_map, "--out-dir", "{fresh_output_directory}"
            ),
            "benchmark_composite": {
                "outputs": [file_identity(path) for path in benchmark_composite],
                "command": _command("experiments.benchmark.compositing.render_benchmark", "--refresh-data"),
                "environment": {"ALPHANOVO_BENCHMARK_OUTPUT_DIR": str(benchmark_composite[0].parent)},
                "publication": "fixed filenames in the selected output directory; regenerate in place",
            },
        },
    )
    _write(product_root / "publication.json", {"producer_map": file_identity(producer_map)})


@app.command()
def reproduce(
    bundle: Path = typer.Option(..., exists=True),
    out_dir: Path = typer.Option(..., help="Fresh directory for catalog panels, motifs, and their companions."),
) -> None:
    """Regenerate an exported panel bundle from its recorded external inputs.

    Parameters
    ----------
    bundle : Path
        Exported producer map; run from its recorded frozen source environment.
    out_dir : Path
        New directory for panels and motifs; the benchmark composite is regenerated in place.
    """
    bundle = bundle.resolve()
    manifest = _read(bundle)
    settings = _settings(Path(manifest["product_root"]))
    _native_inventory(settings)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    os.environ.update(settings["environment"])
    outputs = [out_dir / item["relative_path"] for item in manifest["artifacts"]]
    for recipe in manifest["render_commands"]:
        original = Path(recipe["original_output_root"])
        relocated = out_dir / recipe["relative_output_root"]
        command = [
            str(relocated / Path(arg).relative_to(original)) if Path(arg).is_relative_to(original) else arg
            for arg in recipe["execution"]["command"]
        ]
        _execute(command, out_dir / "commands")
    actual = {path for kind in ("panels", "motifs") for path in (out_dir / kind).rglob("*") if path.is_file()}
    if actual != set(outputs):
        raise ValueError("reproduced output contract differs from the publication bundle")
    typer.echo(out_dir)


@app.command(hidden=True)
def worker(product_root: Path = typer.Option(...), phase: str = typer.Option(...)) -> None:  # noqa: C901, PLR0912 - explicit CLI phase dispatch
    """Execute one internal phase with generation-specific imports and environment.

    Parameters
    ----------
    product_root : Path
        Generation directory containing its product plan.
    phase : str
        One registered product phase.
    """
    product_root = product_root.resolve()
    settings = _settings(product_root)
    campaign = Path(settings["campaign"])
    _registries(product_root)
    rows = _native_inventory(settings)
    if phase != "inventory":
        inventory = _read(product_root / "inventory.json")
        if (
            inventory["native_selection"]["path"] != settings["native_selection"]["path"]
            or inventory["prediction_bindings"] != settings["prediction_bindings"]
            or (inventory["native_limitations"] or {}).get("path") != (settings["native_limitations"] or {}).get("path")
            or inventory["validation_species"] != settings["validation_species"]
            or inventory["validation_policy"] != settings["validation_policy"]
        ):
            raise ValueError("inventory differs from the declared native selection")
        for destination, source in inventory["prediction_bindings"].items():
            path = Path(destination)
            if not path.is_symlink() or str(path.readlink()) != source:
                raise ValueError(f"generation prediction alias changed: {path}")
    if phase != "inventory" and any(
        row["status"] in {"incomplete_native_output", "native_failed"}
        and row["publication_role"] == "test"
        and Path(row["output"]).is_file()
        for row in rows
    ):
        raise ValueError(
            "native outputs lack successful task completion; inspect inventory and repair native wave before scoring"
        )
    if phase == "inventory":
        _stage_predictions(settings["prediction_bindings"])
        _write(
            product_root / "inventory.json",
            {
                "native_selection": settings["native_selection"],
                "native_limitations": settings["native_limitations"],
                "prediction_bindings": settings["prediction_bindings"],
                "validation_species": settings["validation_species"],
                "validation_policy": settings["validation_policy"],
                "tasks": rows,
                "claims": CLAIMS,
            },
        )
    elif phase == "score":
        _score(campaign, settings, rows)
    elif phase == "bootstrap":
        _bootstrap(campaign, settings, rows)
    elif phase == "hla":
        _hla(campaign, settings, rows)
    elif phase == "binding":
        _binding(settings)
    elif phase == "motifs":
        _motifs(settings)
    elif phase == "panels":
        _panels(campaign, settings)
    elif phase == "gate":
        _gate(campaign, settings, rows)
    elif phase == "export":
        if any(row["status"] not in ACCEPTED_NATIVE_STATUSES and row["publication_role"] == "test" for row in rows):
            raise ValueError("native availability changed since publication gate")
        output = (
            ROOT
            / os.environ.get(
                "ALPHANOVO_BENCHMARK_OUTPUT_DIR",
                "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark",
            )
            / "benchmark_composite.pdf"
        ).resolve()
        archive = product_root / "prior_benchmark_composite"
        archive.mkdir(parents=True, exist_ok=False)
        prior = []
        for path in sorted(output.parent.glob("benchmark_composite*")):
            if path.is_file():
                identity = file_identity(path)
                destination = archive / path.name
                shutil.copyfile(path, destination)
                prior.append({"original": identity, "backup": file_identity(destination)})
        _write(archive / "manifest.json", {"files": prior})
        _execute(
            _command("experiments.benchmark.compositing.render_benchmark", "--refresh-data"),
            product_root / "commands/export",
        )
        benchmark_composite = [output, output.with_suffix(".png")]
        _export_artifacts(campaign, settings, benchmark_composite)
    else:
        raise typer.BadParameter(f"phase must be one of {PHASES}")


@app.command()
def run(
    product_root: Path = typer.Option(...), phase: str = typer.Option(..., help="One explicit phase or all.")
) -> None:
    """Execute generation-specific producers with fixed benchmark composite filenames.

    Parameters
    ----------
    product_root : Path
        Independently addressed generation containing its immutable plan.
    phase : str
        One registered phase or ``all``.
    """
    product_root = product_root.resolve()
    settings = _settings(product_root)
    selected = PHASES if phase == "all" else (phase,)
    if any(item not in PHASES for item in selected):
        raise typer.BadParameter(f"phase must be all or one of {PHASES}")
    os.environ.update(settings["environment"])
    for key in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "DENOVO_SPECTRA_CACHE"):
        Path(settings["environment"][key]).mkdir(parents=True, exist_ok=True)
    for item in selected:
        marker = product_root / "phases" / f"{item}.json"
        if marker.exists():
            completed = _read(marker)
            if phase == "all" and completed["plan"]["path"] == str(product_root / "plan.json"):
                typer.echo(f"{item}: already completed for this product generation")
                continue
            raise ValueError(
                f"phase already completed: {marker}; use a fresh product generation rather than overwrite provenance"
            )
        _execute(settings["commands"][item], product_root / "commands" / item)
        _write(
            marker,
            {
                "phase": item,
                "completed_at": datetime.now(UTC).isoformat(),
                "claims": CLAIMS,
                "plan": file_identity(product_root / "plan.json"),
                "command": settings["commands"][item],
                "environment": settings["environment"],
                "packages": _packages(),
            },
        )
        typer.echo(f"{item}: complete ({marker})")


if __name__ == "__main__":
    app()
