"""Submit provenance-bound Figure 5 stages after successful search completion."""

import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from experiments.metaproteomics_explorations.artifact_paths import SHARED_ROOT

app = typer.Typer(add_completion=False)
PARTITION = "p.hpcl94c"
ACCOUNT = "b_borgwardt"
NEW_MODULES = (
    "figure5_search_results.py",
    "figure5_taxonomy.py",
    "figure5_artwork.py",
    "figure5_pipeline.py",
    "figure5_publication.py",
)
MAPPING_HELPERS = (
    "anchor_mapping_inputs.py",
    "anchor_mapping_runner.py",
    "anchor_mapping_evidence.py",
    "anchor_figure_catalogue.py",
    "anchor_figure_data.py",
    "anchor_mapping_figure.py",
)
POSTSEARCH_DEPENDENCIES = (
    "experiments/metaproteomics_explorations/validation.py",
    "outputs/anchor_mapping_engine.cpp",
)
VALIDATION_MODULES = (
    "reinjection_results",
    "uhgp_clustering_mapping",
    "uhgp_clustering_links",
    "uhgp_clustering_align",
    "uhgp_clustering_spectra",
    "uhgp_clustering_report",
)
VALIDATION_TESTS = (
    "tests/conftest.py",
    "tests/unit/test_reinjection_screen.py",
    "tests/test_reinjection_cohort.py",
    "tests/test_data/msfragger_native_digest.json",
)
_IMPORT_PROBE = """
import importlib
import json
import sys
from pathlib import Path

from typer.testing import CliRunner

source = Path(sys.argv[1]).resolve(strict=True)
names = json.loads(sys.argv[2])
sys.path.insert(0, str(source))
for name in names:
    module = importlib.import_module(name)
    result = CliRunner().invoke(module.app, ["--help"])
    if result.exit_code != 0:
        raise RuntimeError(f"Frozen CLI failed: {name}: {result.output}") from result.exception
prefixes = tuple({name.split(".")[0] for name in names} | {"alphanovo", "scripts", "experiments", "outputs"})
files = {}
for name, module in tuple(sys.modules.items()):
    if name.split(".")[0] not in prefixes or module is None:
        continue
    filename = vars(module).get("__file__")
    if filename is None:
        continue
    path = Path(filename).resolve(strict=True)
    if not path.is_relative_to(source):
        raise ValueError(f"Producer imported outside frozen source: {name}: {path}")
    files[name] = str(path.relative_to(source))
print(json.dumps({"modules": names, "files": files}, sort_keys=True))
"""


@dataclass(frozen=True)
class Resources:
    """One CPU allocation, expressed in physical cores and GiB."""

    cpus: int
    memory_gb: int
    hours: int

    def __post_init__(self) -> None:
        if min(self.cpus, self.memory_gb, self.hours) < 1:
            raise ValueError("Every stage needs positive CPU, memory and time limits")


@dataclass(frozen=True)
class Placement:
    """Explicit CPU partition and bounded node selection for a new submission."""

    partition: str
    nodes: tuple[str, ...]

    def __post_init__(self) -> None:
        partitions = self.partition.split(",")
        if len(set(partitions)) != len(partitions):
            raise ValueError("Repeated partition names")
        if partitions == [PARTITION]:
            if self.nodes:
                raise ValueError("The CPU partition uses its scheduler's node selection")
        elif set(partitions) <= {PARTITION, "p.hpcl93", "p.hpcl8"}:
            patterns = {
                PARTITION: r"hpcl940[45]",
                "p.hpcl93": r"hpcl93(?:0[2-9]|1[0-9]|20)",
                "p.hpcl8": r"hpcl80(?:0[5-9]|[1-5][0-9])",
            }
            groups = {
                name: [node for node in self.nodes if re.fullmatch(pattern, node)] for name, pattern in patterns.items()
            }
            backfill = groups["p.hpcl93"] + groups["p.hpcl8"]
            if not 1 <= len(backfill) <= 3 or len(set(self.nodes)) != len(self.nodes):
                raise ValueError("Backfill must select one to three distinct co-tenant nodes")
            represented = {name for name, nodes in groups.items() if nodes}
            if sum(map(len, groups.values())) != len(self.nodes) or represented != set(partitions):
                raise ValueError("Node bounds must match the approved CPU and backfill partitions")
        else:
            raise ValueError("Figure 5 CPU work requires p.hpcl94c or explicitly scoped co-tenant backfill")


@dataclass(frozen=True)
class Stage:
    """A Python command with explicit scientific prerequisites and outputs."""

    name: str
    argv: tuple[str, ...]
    needs: tuple[str, ...]
    resources: Resources
    certificates: tuple[str, ...]
    packages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if re.fullmatch(r"[a-zA-Z0-9_-]+", self.name) is None:
            raise ValueError("Stage names must be valid file and SLURM job names")
        if len(self.argv) < 2 or self.argv[0] != "-m":
            raise ValueError("Stages must invoke an explicit frozen Python module")
        if not self.certificates:
            raise ValueError("A stage must publish a scientific or execution certificate")
        if any(re.fullmatch(r"[a-zA-Z0-9_-]+==[0-9.]+", package) is None for package in self.packages):
            raise ValueError("Additional stage packages must use exact numeric version pins")
        if (
            len(self.argv) > 2
            and self.argv[1] == "experiments.metaproteomics_explorations.figure5_taxonomy"
            and self.argv[2] in {"prepare", "profile"}
        ):
            workers = int(self.argv[self.argv.index("--workers") + 1])
            if not 0 < workers <= self.resources.cpus:
                raise ValueError("Taxonomy workers require at least as many allocated physical CPUs")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _replace(path: Path, value: dict) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    _write_new(temporary, value)
    temporary.replace(path)


def _identity(path: Path) -> dict:
    path = path.resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(block)
    return {"path": str(path), "size": path.stat().st_size, "sha256": digest.hexdigest()}


def _validate_identity(value: dict) -> None:
    actual = _identity(Path(value["path"]))
    if any(actual[key] != value[key] for key in ("path", "size", "sha256")):
        raise ValueError(f"Bound pipeline input changed: {value['path']}")


def _execute(argv: list[str], *, capture: bool = True, cwd: Path | None = None) -> subprocess.CompletedProcess:
    executable = shutil.which(argv[0])
    if executable is None:
        raise FileNotFoundError(f"Required executable is unavailable: {argv[0]}")
    # Arguments come from the immutable, reviewed stage plan; never invoke a shell.
    return subprocess.run([executable, *argv[1:]], check=True, capture_output=capture, text=True, cwd=cwd)  # noqa: S603


def _run_provenance(run_root: Path) -> Path:
    root = run_root.resolve(strict=True)
    shared = SHARED_ROOT.resolve(strict=True)
    if root.parent != shared / "outputs":
        raise ValueError("Figure 5 runs must live directly beneath the canonical shared outputs root")
    return shared / "provenance" / root.name


def _ordered_stages(stages: list[dict], external: dict[str, str | None]) -> list[dict]:
    remaining = {row["name"]: row for row in stages}
    if len(remaining) != len(stages) or set(remaining) & set(external):
        raise ValueError("Repeated or ambiguous stage names")
    known = set(remaining) | set(external)
    for row in stages:
        for prerequisite in row["needs"]:
            if prerequisite not in known:
                raise ValueError(f"Unknown prerequisite {prerequisite} for {row['name']}")
        Stage(
            row["name"],
            tuple(row["argv"]),
            tuple(row["needs"]),
            Resources(**row["resources"]),
            tuple(row["certificates"]),
            tuple(row.get("packages", ())),
        )
    ordered, ready = [], set(external)
    while remaining:
        current = [row for row in remaining.values() if set(row["needs"]) <= ready]
        if not current:
            raise ValueError("Pipeline dependencies contain a cycle")
        for row in current:
            ordered.append(row)
            ready.add(row["name"])
            del remaining[row["name"]]
    return ordered


def search_prerequisites(run_root: Path) -> dict[str, str | None]:
    """Resolve completed searches to certificates and live searches to job IDs.

    Parameters
    ----------
    run_root : pathlib.Path
        Prepared intact-search generation in shared storage.

    Returns
    -------
    dict
        Search prerequisite names mapped to live job IDs or certified completion.
    """
    prepared_path = run_root / "PREPARED.json"
    prepared = _read(prepared_path)
    if prepared["status"] != "complete":
        raise ValueError("Search input preparation is incomplete")
    submitted = _read(_run_provenance(run_root) / "SUBMITTED.json")
    result = {}
    for row in prepared["searches"]:
        name = row["name"]
        certificate = run_root / "searches" / name / "MATCHED_COMPLETE.json"
        if certificate.exists():
            complete = _read(certificate)
            if complete["status"] != "complete" or complete["name"] != name or complete["runs"] != row["runs"]:
                raise ValueError(f"Invalid matched-search certificate: {name}")
            _validate_identity(complete["preparation"])
            _validate_identity(complete["search"])
            if Path(complete["preparation"]["path"]).resolve() != prepared_path.resolve():
                raise ValueError(f"Search belongs to a different input generation: {name}")
            result[f"search-{name}"] = None
        elif row["runs"] == 48:
            result[f"search-{name}"] = submitted["jobs"][name]
        else:
            index = submitted["array_index_to_search"].index(name)
            result[f"search-{name}"] = f"{submitted['jobs']['four_run_array']}_{index}"
    return result


def report_stages(run_root: Path) -> list[dict]:
    """Build per-search report stages with one complete-input fan-out gate.

    Parameters
    ----------
    run_root : pathlib.Path
        Prepared shared search generation.

    Returns
    -------
    list of dict
        Dependency stages for all searches and their accepted-population reducer.
    """
    prepared = _read(run_root / "PREPARED.json")
    names = [row["name"] for row in prepared["searches"]]
    pilot = "crossfit_A_augmented"
    if pilot not in names:
        raise ValueError("The representative full four-run report input is absent")
    module = "experiments.metaproteomics_explorations.figure5_search_results"
    stages = []
    for name in names:
        needs = [f"search-{name}"]
        if name != pilot:
            needs.append(f"report-{pilot}")
        stages.append(
            asdict(
                Stage(
                    f"report-{name}",
                    ("-m", module, "prepare", "--run-root", str(run_root), "--search", name),
                    tuple(needs),
                    Resources(4, 32, 2),
                    (str(run_root / "reporting" / "searches" / name / "COMPLETE.json"),),
                )
            )
        )
    for scope in ("reinjection", "pooled", "all"):
        selected = (
            names if scope == "all" else [name for name in names if name.startswith("pooled_") == (scope == "pooled")]
        )
        destination = "summary" if scope == "all" else scope
        stage_name = "aggregate" if scope == "all" else f"aggregate-{scope}"
        stages.append(
            asdict(
                Stage(
                    stage_name,
                    ("-m", module, "aggregate", "--run-root", str(run_root), "--scope", scope, "--workers", "32"),
                    tuple(f"report-{name}" for name in selected),
                    Resources(16, 64, 2),
                    (str(run_root / "reporting" / destination / "COMPLETE.json"),),
                )
            )
        )
    return stages


def _new_producers(repository: Path, modules: tuple[str, ...], assets: dict[str, str]) -> dict[str, Path]:
    if "figure5_pipeline.py" not in modules or not set(modules) <= set(NEW_MODULES):
        raise ValueError("Each plan must explicitly select tested postsearch modules and its runner")
    additions = {
        f"experiments/metaproteomics_explorations/{name}": repository / "experiments/metaproteomics_explorations" / name
        for name in modules
    }
    additions.update({f"outputs/{name}": repository / "outputs" / name for name in MAPPING_HELPERS})
    if "figure5_artwork.py" in modules:
        additions.update({relative: repository / relative for relative in VALIDATION_TESTS})
    if (repository / "outputs/__init__.py").exists():
        additions["outputs/__init__.py"] = repository / "outputs/__init__.py"
    additions.update({f"figure5_assets/{name}": Path(path) for name, path in assets.items()})
    return additions


def _source_records(source: Path, files: list[dict]) -> dict[str, dict]:
    records = {}
    for row in files:
        relative = row["relative"]
        path = (source / relative).resolve(strict=True)
        if relative in records or not path.is_relative_to(source) or path != Path(row["snapshot"]["path"]):
            raise ValueError(f"Ambiguous or foreign frozen source producer: {relative}")
        _validate_identity(row["snapshot"])
        records[relative] = row["snapshot"]
    return records


def _source_imports(source: Path, modules: tuple[str, ...], files: list[dict]) -> dict:
    source = source.resolve(strict=True)
    records = _source_records(source, files)
    names = sorted(set(modules))
    if not names or any(re.fullmatch(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+", name) is None for name in names):
        raise ValueError("Frozen import checks need explicit Python module names")
    interpreter = source / ".venv/bin/python"
    if not interpreter.is_file():
        raise FileNotFoundError(f"Frozen Python environment is unavailable: {interpreter}")
    # Isolated Python ignores ambient PYTHONPATH; the probe checks every local producer's origin.
    result = subprocess.run(  # noqa: S603 -- explicit frozen interpreter and a constant, read-only import probe
        [str(interpreter), "-I", "-B", "-c", _IMPORT_PROBE, str(source), json.dumps(names)],
        cwd=source,
        env=os.environ | {"MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"Frozen stage imports or CLI failed:\n{result.stdout}{result.stderr}")
    imported = json.loads(result.stdout)
    if imported["modules"] != names:
        raise ValueError("Frozen import probe did not check every requested module")
    for name, relative in imported["files"].items():
        if relative not in records:
            raise ValueError(f"Imported producer is missing from SOURCE: {name}: {relative}")
    if "outputs.anchor_mapping_runner" in imported["files"] and "outputs/anchor_mapping_engine.cpp" not in records:
        raise ValueError("Frozen mapping runner requires its native C++ source")
    return {"modules": names, "files": {name: records[relative] for name, relative in imported["files"].items()}}


def validate_source_imports(source_manifest: Path, modules: tuple[str, ...]) -> dict:
    """Check module and CLI imports using only the bound frozen Python producers.

    Parameters
    ----------
    source_manifest : pathlib.Path
        Complete immutable source manifest containing producer file identities.
    modules : tuple of str
        Fully qualified stage modules whose imports and CLI help must succeed.

    Returns
    -------
    dict
        Requested modules and identities of every imported local producer.
    """
    source = _read(source_manifest)
    if source["status"] != "complete":
        raise ValueError("Stage import checks require a complete frozen source")
    return _source_imports(Path(source["source"]), modules, source["files"])


def freeze_source(
    run_root: Path,
    repository: Path,
    destination: Path,
    assets: dict[str, str],
    modules: tuple[str, ...],
) -> Path:
    """Extend the immutable search snapshot with the postsearch producer closure.

    Parameters
    ----------
    run_root : pathlib.Path
        Prepared search generation.
    repository : pathlib.Path
        Checkout containing the new postsearch modules and mapping helpers.
    destination : pathlib.Path
        Empty provenance directory for this pipeline generation.
    assets : dict
        Relative snapshot asset paths mapped to their original producer paths.
    modules : tuple of str
        Tested new module filenames required by this plan, including its runner.

    Returns
    -------
    pathlib.Path
        Immutable source manifest for the new pipeline snapshot.
    """
    previous_manifest = _run_provenance(run_root) / "SOURCE.json"
    previous = _read(previous_manifest)
    old_source = Path(previous["source"])
    source = destination / "source"
    source.mkdir(parents=True, exist_ok=False)
    files = []
    for row in previous["source_files"]:
        relative = row["relative"]
        original = old_source / relative
        identity = _identity(original)
        if identity["sha256"] != row["sha256"] or identity["size"] != row["size"]:
            raise ValueError(f"Original search producer changed: {relative}")
        copied = source / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, copied)
        if _identity(original) != identity or _identity(copied)["sha256"] != row["sha256"]:
            raise ValueError(f"Original producer changed during snapshot: {relative}")
        copied.chmod(0o444)
        files.append({"relative": relative, "original": identity, "snapshot": _identity(copied)})
    additions = _new_producers(repository, modules, assets)
    inherited = {row["relative"] for row in files}
    if inherited & additions.keys():
        raise ValueError("Postsearch producers must not replace the frozen search implementation")
    additions.update(
        {relative: repository / relative for relative in POSTSEARCH_DEPENDENCIES if relative not in inherited}
    )
    for relative, original in additions.items():
        copied = source / relative
        if not copied.resolve().is_relative_to(source.resolve()):
            raise ValueError("Snapshot asset escapes its source directory")
        copied.parent.mkdir(parents=True, exist_ok=True)
        before = _identity(original)
        shutil.copyfile(original, copied)
        if _identity(original) != before or _identity(copied)["sha256"] != before["sha256"]:
            raise ValueError(f"Postsearch producer changed during snapshot: {original}")
        copied.chmod(0o444)
        files.append({"relative": relative, "original": before, "snapshot": _identity(copied)})
    environment = (old_source / ".venv").resolve(strict=True)
    (source / ".venv").symlink_to(environment, target_is_directory=True)
    import_modules = tuple(f"experiments.metaproteomics_explorations.{Path(name).stem}" for name in modules)
    if "figure5_artwork.py" in modules:
        import_modules += tuple(f"experiments.metaproteomics_explorations.{name}" for name in VALIDATION_MODULES)
    imports = _source_imports(source, import_modules, files)
    manifest = destination / "SOURCE.json"
    _write_new(
        manifest,
        {
            "status": "complete",
            "created_utc": datetime.now(UTC).isoformat(),
            "source": str(source.resolve()),
            "previous_source": _identity(previous_manifest),
            "python_environment": str(environment),
            "files": files,
            "imports": imports,
        },
    )
    manifest.chmod(0o444)
    return manifest


def _script(plan: Path, stage: dict, source: Path, logs: Path, placement: Placement) -> str:
    resource = Resources(**stage["resources"])
    overlay = [argument for package in stage.get("packages", ()) for argument in ("--with", package)]
    invocation = shlex.join(
        [
            "uv",
            "run",
            "--no-sync",
            *overlay,
            "python",
            "-m",
            "experiments.metaproteomics_explorations.figure5_pipeline",
            "run-stage",
            "--plan",
            str(plan),
            "--stage",
            stage["name"],
        ]
    )
    return "\n".join(
        [
            "#!/bin/bash -l",
            f"#SBATCH --partition={placement.partition}",
            *([f"#SBATCH --nodelist={','.join(placement.nodes)}"] if placement.nodes else []),
            f"#SBATCH --account={ACCOUNT}",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            f"#SBATCH --cpus-per-task={resource.cpus}",
            f"#SBATCH --mem={resource.memory_gb}G",
            f"#SBATCH --time={resource.hours}:00:00",
            f"#SBATCH --job-name=fig5_{stage['name']}",
            f"#SBATCH --output={logs}/%x_%j.log",
            "set -euo pipefail",
            f"TASK_SOURCE={shlex.quote(str(source))}",
            'export PYTHONPATH="$TASK_SOURCE"',
            "export PYTHONDONTWRITEBYTECODE=1",
            'export FIGURE5_SOURCE_ASSETS="$TASK_SOURCE/figure5_assets"',
            "export SLURM_CPU_BIND=none",
            'cd "$TASK_SOURCE"',
            invocation,
            "",
        ]
    )


def _seconds(value: str) -> int:
    days = 0
    if "-" in value:
        day_text, value = value.split("-", 1)
        days = int(day_text)
    fields = [int(item) for item in value.split(":")]
    if len(fields) == 2:
        fields.insert(0, 0)
    hours, minutes, seconds = fields
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def verify_allocation(job_id: str, resources: Resources, placement: Placement) -> dict:
    """Read back effective limits before accepting a submitted stage.

    Parameters
    ----------
    job_id : str
        Submitted SLURM job identifier.
    resources : Resources
        Explicit physical-core, memory and time request.
    placement : Placement
        Reviewed partition and any co-tenant node bounds.

    Returns
    -------
    dict
        Effective scheduler fields and their original output.
    """
    output = _execute(["scontrol", "show", "job", job_id, "-o"]).stdout
    fields = dict(re.findall(r"(?:^|\s)([A-Za-z/]+)=([^\s]+)", output))
    memory = fields["MinMemoryNode"]
    match = re.fullmatch(r"([\d.]+)([KMGT]?)", memory)
    if match is None:
        raise ValueError(f"Unknown scheduler memory unit: {memory}")
    amount, unit = match.groups()
    memory_gb = float(amount) * {"": 1 / 1024, "K": 1 / 1024**2, "M": 1 / 1024, "G": 1, "T": 1024}[unit]
    if (
        not set(fields["Partition"].split(",")) <= set(placement.partition.split(","))
        or fields["Account"] != ACCOUNT
        or fields["NumNodes"] not in ("1", "1-1")
        or int(fields["CPUs/Task"]) != resources.cpus
        or int(fields["NumCPUs"]) not in (resources.cpus, 2 * resources.cpus)
        or memory_gb != resources.memory_gb
        or _seconds(fields["TimeLimit"]) != resources.hours * 3600
        or any(value.startswith("gres/") for value in fields["ReqTRES"].split(","))
    ):
        raise ValueError(f"Effective allocation differs from the planned resources: {output}")
    if placement.nodes:
        requested = _execute(["scontrol", "show", "hostnames", fields["ReqNodeList"]]).stdout.split()
        if set(requested) != set(placement.nodes):
            raise ValueError(f"Effective backfill node bounds differ from the reviewed placement: {output}")
    elif fields["ReqNodeList"] != "(null)":
        raise ValueError(f"Effective node bounds differ from the reviewed placement: {output}")
    return {"job_id": job_id, "fields": fields, "scontrol": output.strip()}


def _submitted_id(output: str) -> str:
    job_id = output.strip().split(";", 1)[0]
    if re.fullmatch(r"\d+", job_id) is None:
        raise ValueError(f"SLURM did not return a job ID: {output}")
    return job_id


def _submission_source(plan: dict, stages: list[dict]) -> Path:
    _validate_identity(plan["source_manifest"])
    manifest = Path(plan["source_manifest"]["path"])
    validate_source_imports(
        manifest,
        ("experiments.metaproteomics_explorations.figure5_pipeline", *(row["argv"][1] for row in stages)),
    )
    _validate_identity(plan["source_manifest"])
    return Path(_read(manifest)["source"])


def submit_plan(plan_path: Path) -> dict:
    """Submit or resume a dependency DAG and record each effective allocation.

    Parameters
    ----------
    plan_path : pathlib.Path
        Immutable plan bound to the producer snapshot and prerequisite jobs.

    Returns
    -------
    dict
        Durable receipt containing every successfully submitted stage job.
    """
    plan = _read(plan_path)
    placement = Placement(plan["placement"]["partition"], tuple(plan["placement"]["nodes"]))
    ordered = _ordered_stages(plan["stages"], plan["external_dependencies"])
    source = _submission_source(plan, ordered)
    logs = Path(plan["logs"])
    logs.mkdir(parents=True, exist_ok=True)
    receipt_path = plan_path.parent / "SUBMITTED.json"
    with (plan_path.parent / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt: dict
        if receipt_path.exists():
            receipt = _read(receipt_path)
            if receipt["plan"] != _identity(plan_path):
                raise ValueError("Submission receipt belongs to another plan")
        else:
            receipt = {
                "status": "submitting",
                "created_utc": datetime.now(UTC).isoformat(),
                "plan": _identity(plan_path),
                "placement": asdict(placement),
                "jobs": {},
            }
        try:
            jobs = {
                **plan["external_dependencies"],
                **{name: value["job_id"] for name, value in receipt["jobs"].items()},
            }
            for row in ordered:
                if row["name"] in receipt["jobs"]:
                    if "effective_allocation" not in receipt["jobs"][row["name"]]:
                        receipt["jobs"][row["name"]]["effective_allocation"] = verify_allocation(
                            receipt["jobs"][row["name"]]["job_id"],
                            Resources(**row["resources"]),
                            placement,
                        )
                        _replace(receipt_path, receipt)
                    continue
                dependencies = sorted({jobs[name] for name in row["needs"] if jobs[name] is not None})
                script_path = plan_path.parent / "scripts" / f"{row['name']}.sbatch"
                script_path.parent.mkdir(exist_ok=True)
                if not script_path.exists():
                    script_path.write_text(_script(plan_path.resolve(), row, source, logs, placement))
                    script_path.chmod(0o444)
                command = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes"]
                if dependencies:
                    command.append(f"--dependency=afterok:{':'.join(dependencies)}")
                command.append(str(script_path))
                submitted = _execute(command)
                job_id = _submitted_id(submitted.stdout)
                receipt["jobs"][row["name"]] = {
                    "job_id": job_id,
                    "dependencies": dependencies,
                    "command": command,
                    "script": _identity(script_path),
                    "submitted_utc": datetime.now(UTC).isoformat(),
                }
                jobs[row["name"]] = job_id
                _replace(receipt_path, receipt)
                receipt["jobs"][row["name"]]["effective_allocation"] = verify_allocation(
                    job_id, Resources(**row["resources"]), placement
                )
                _replace(receipt_path, receipt)
                logger.info("Queued {} as {} after {}", row["name"], job_id, dependencies)
            receipt["status"] = "submitted"
        except Exception as error:
            receipt["status"] = "partial"
            receipt["error"] = str(error)
            _replace(receipt_path, receipt)
            raise
        _replace(receipt_path, receipt)
    return receipt


def _parent_prerequisite(name: str, parent: dict, receipt: dict, parent_path: Path) -> tuple[str | None, Path]:
    if name in receipt["jobs"]:
        job_id = receipt["jobs"][name]["job_id"]
        path = parent_path.parent / "stages" / name / "COMPLETE.json"
    elif name in parent["external_dependencies"]:
        job_id = parent["external_dependencies"][name]
        if name.startswith("search-"):
            path = Path(parent["run_root"]) / "searches" / name.removeprefix("search-") / "MATCHED_COMPLETE.json"
        else:
            path = Path(parent["external_certificates"][name])
    else:
        raise ValueError(f"Child prerequisite is not owned by its parent pipeline: {name}")
    if path.exists():
        _result_certificate(path)
        job_id = None
    return job_id, path


def _release_receipt(plan_path: Path) -> None:
    submitted = submit_plan(plan_path)
    release = plan_path.parent / "RELEASED.json"
    if not release.exists():
        _write_new(
            release,
            {
                "status": "complete",
                "plan": _identity(plan_path),
                "submission": _identity(plan_path.parent / "SUBMITTED.json"),
                "jobs": submitted["jobs"],
            },
        )


def release_plan(parent_path: Path, definition_path: Path, generation: str) -> Path:
    """Queue a runtime-sized child DAG from the same immutable producer snapshot.

    Parameters
    ----------
    parent_path : pathlib.Path
        Submitted parent pipeline plan.
    definition_path : pathlib.Path
        Completed stage's concrete child-stage definition.
    generation : str
        New child provenance directory name.

    Returns
    -------
    pathlib.Path
        Submitted immutable child plan.
    """
    if re.fullmatch(r"[a-zA-Z0-9_-]+", generation) is None:
        raise ValueError("Invalid child pipeline generation")
    parent, specification = _read(parent_path), _read(definition_path)
    receipt = _read(parent_path.parent / "SUBMITTED.json")
    if receipt["plan"] != _identity(parent_path):
        raise ValueError("Parent job receipt belongs to another pipeline")
    destination = parent_path.parent / generation
    plan_path = destination / "PLAN.json"
    if plan_path.exists():
        existing = _read(plan_path)
        if (
            existing["parent_plan"] != _identity(parent_path)
            or existing["definition"] != _identity(definition_path)
            or existing["source_manifest"] != parent["source_manifest"]
        ):
            raise ValueError("Child plan already exists with different bound inputs or producers")
        _release_receipt(plan_path)
        return plan_path
    stages = specification["stages"]
    names = {row["name"] for row in stages}
    prerequisites = {name for row in stages for name in row["needs"]} - names
    external, certificates = {}, {}
    for name in sorted(prerequisites):
        external[name], path = _parent_prerequisite(name, parent, receipt, parent_path)
        certificates[name] = str(path)
    if "SLURM_JOB_ID" in os.environ:
        coordinator = os.environ["FIGURE5_STAGE"]
        external["coordinator"] = os.environ["SLURM_JOB_ID"]
        certificates["coordinator"] = str(parent_path.parent / "stages" / coordinator / "COMPLETE.json")
        stages = [{**row, "needs": [*row["needs"], "coordinator"]} for row in stages]
    _ordered_stages(stages, external)
    destination.mkdir(exist_ok=True)
    configuration = {
        "status": "complete",
        "run_root": parent["run_root"],
        "parent_plan": _identity(parent_path),
        "definition": _identity(definition_path),
        "source_manifest": parent["source_manifest"],
        "placement": parent["placement"],
        "external_dependencies": external,
        "external_certificates": certificates,
        "stages": stages,
        "logs": str(Path(parent["logs"]) / generation),
    }
    _write_new(plan_path, configuration)
    plan_path.chmod(0o444)
    _release_receipt(plan_path)
    return plan_path


def _validation_registration(parent_path: Path, released_path: Path, scope: str) -> dict:
    final_stages = {"reinjection": "reinjection-validation-report", "pooled": "clustering-report"}
    if scope not in final_stages:
        raise ValueError("Unknown validation population")
    parent, released = _read(parent_path), _read(released_path)
    if released["status"] != "complete":
        raise ValueError("Validation fan-out has not been completely submitted")
    _validate_identity(parent["source_manifest"])
    _validate_identity(released["plan"])
    _validate_identity(released["release"])
    child_path = Path(released["plan"]["path"])
    child = _read(child_path)
    if child["parent_plan"] != _identity(parent_path) or child["run_root"] != parent["run_root"]:
        raise ValueError("Validation fan-out belongs to another parent or run")
    if child["source_manifest"] != parent["source_manifest"]:
        raise ValueError("Validation fan-out uses different frozen producers")
    source = _read(Path(parent["source_manifest"]["path"]))
    if "experiments/metaproteomics_explorations/figure5_artwork.py" not in {row["relative"] for row in source["files"]}:
        raise ValueError("Validation publication requires a frozen artwork producer")
    submitted_path = child_path.parent / "SUBMITTED.json"
    submitted = _read(submitted_path)
    release = _read(Path(released["release"]["path"]))
    if submitted["status"] != "submitted" or submitted["plan"] != released["plan"]:
        raise ValueError("Validation publication requires the complete fan-out job receipt")
    if release["submission"] != _identity(submitted_path):
        raise ValueError("Validation release no longer binds its actual submitted jobs")
    final = final_stages[scope]
    if final not in submitted["jobs"] or not any(row["name"] == final for row in child["stages"]):
        raise ValueError("Validation fan-out did not queue its final scientific report")
    return {
        "scope": scope,
        "run_root": parent["run_root"],
        "source_manifest": parent["source_manifest"],
        "fanout_receipt": _identity(released_path),
        "plan": released["plan"],
        "submission": _identity(submitted_path),
        "report_stage": final,
        "job_id": submitted["jobs"][final]["job_id"],
        "certificate": str(child_path.parent / "stages" / final / "COMPLETE.json"),
    }


def _registered_report_certificate(path: Path, registration: dict, source_manifest: dict) -> dict:
    value = _read(path)
    expected = {
        "plan": registration["plan"],
        "source_manifest": source_manifest,
        "stage": registration["report_stage"],
        "slurm_job_id": registration["job_id"],
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Completed validation report belongs to different registered jobs or producers")
    _validate_identity(registration["plan"])
    _validate_identity(registration["submission"])
    for output in value["outputs"]:
        _validate_identity(output)
    return _result_certificate(path)


def _validation_artwork_plan(directory: Path, registry: dict) -> Path:
    root = Path(registry["run_root"])
    source = Path(_read(Path(registry["source_manifest"]["path"]))["source"])
    external, certificates = {}, {}
    for scope, registration in registry["populations"].items():
        name = f"validation-{scope}"
        path = Path(registration["certificate"])
        external[name] = None if path.exists() else registration["job_id"]
        if path.exists():
            _registered_report_certificate(path, registration, registry["source_manifest"])
        certificates[name] = str(path)
    stage = Stage(
        "validation-artwork",
        (
            "-m",
            "experiments.metaproteomics_explorations.figure5_artwork",
            "render-validation",
            "--run-root",
            str(root),
            "--reinjection-root",
            str(root / "validation/reinjection"),
            "--clustering-root",
            str(root / "validation/clustering"),
            "--output",
            str(root / "artwork/validation"),
            "--producer-root",
            str(source / "figure5_assets"),
        ),
        tuple(sorted(external)),
        Resources(4, 32, 2),
        (str(root / "artwork/validation/COMPLETE.json"),),
        ("pypdf==6.19.0",),
    )
    plan = directory / "artwork/PLAN.json"
    if plan.exists():
        existing = _read(plan)
        if (
            existing["populations"] != registry["populations"]
            or existing["source_manifest"] != registry["source_manifest"]
        ):
            raise ValueError("Validation artwork is already bound to different populations")
        return plan
    _write_new(
        plan,
        {
            "status": "complete",
            "run_root": str(root),
            "source_manifest": registry["source_manifest"],
            "placement": asdict(Placement(PARTITION, ())),
            "populations": registry["populations"],
            "external_dependencies": external,
            "external_certificates": certificates,
            "stages": [asdict(stage)],
            "logs": str(SHARED_ROOT.resolve() / "logs" / root.name / directory.name / "artwork"),
        },
    )
    plan.chmod(0o444)
    return plan


def register_validation(parent: Path, released: Path, scope: str, output: Path) -> dict:
    """Join independently released validation populations into one artwork job.

    Parameters
    ----------
    parent, released : pathlib.Path
        Executing coordinator's immutable plan and its complete fan-out receipt.
    scope : str
        Reinjection or pooled validation population.
    output : pathlib.Path
        New execution receipt beneath this run's shared output directory.

    Returns
    -------
    dict
        Registration receipt; the second population releases the artwork job.
    """
    registration = _validation_registration(parent, released, scope)
    root = Path(registration["run_root"])
    if not output.resolve().is_relative_to(root):
        raise ValueError("Validation registration output must stay beneath its shared run")
    directory = _run_provenance(root) / ("validation_join_" + registration["source_manifest"]["sha256"][:16])
    directory.mkdir(exist_ok=True)
    with (directory / ".registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry_path = directory / "REGISTERED.json"
        registry: dict = (
            _read(registry_path)
            if registry_path.exists()
            else {
                "status": "registered",
                "run_root": str(root),
                "source_manifest": registration["source_manifest"],
                "populations": {},
            }
        )
        if registry["source_manifest"] != registration["source_manifest"] or registry["run_root"] != str(root):
            raise ValueError("Validation populations have different run or producer bindings")
        if scope in registry["populations"] and registry["populations"][scope] != registration:
            raise ValueError("Validation population already registered different scientific jobs")
        registry["populations"][scope] = registration
        _replace(registry_path, registry)
        value: dict = {
            "status": "complete",
            "registration": registration,
            "registry": str(registry_path),
            "scientific_scope": "publication queue coordination; no new scientific measurement",
        }
        if set(registry["populations"]) == {"reinjection", "pooled"}:
            artwork = _validation_artwork_plan(directory, registry)
            _release_receipt(artwork)
            value["artwork_plan"] = _identity(artwork)
            value["artwork_submission"] = _identity(artwork.parent / "SUBMITTED.json")
        else:
            value["waiting_for"] = sorted({"reinjection", "pooled"} - set(registry["populations"]))
        if not output.exists():
            _write_new(output, value)
        elif _read(output)["registration"] != registration:
            raise ValueError("Registration execution receipt belongs to different scientific jobs")
    return value


@app.command("register-validation")
def register_validation_cli(
    parent: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    receipt: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    scope: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Queue validation artwork once both complete report populations are scheduled."""
    typer.echo(json.dumps(register_validation(parent, receipt, scope, output), indent=2))


def mapping_resources(profile: dict) -> tuple[Resources, int, dict]:
    """Size the complete scan from whole-partition timing and shared-index memory.

    Parameters
    ----------
    profile : dict
        Explicitly incomplete full-query, whole-reference-partition measurement.

    Returns
    -------
    tuple
        Physical allocation, pinned worker count and scheduling estimate.
    """
    if profile["status"] != "profile_complete" or profile["scientific_complete"] is not False:
        raise ValueError("Complete scanning requires an explicit technical resource profile")
    if not profile["coverage"]["uncovered_queries"]:
        return Resources(4, 32, 2), 4, {"basis": "all query/reference pairs already certified; cache assembly only"}
    measured = profile["resources"]
    observed = measured["workers_observed"]
    if observed < 1 or any(part["measured_partitions"] < 1 for part in profile["partitions"].values()):
        raise ValueError("The resource profile did not complete every required representative reference")
    workers = 64
    fixed_kib = measured["index_owner_peak_rss_kib"] + measured["coordinator_peak_rss_kib"]
    per_worker_kib = max(measured["worker_pss_sum_kib"] / observed, measured["max_worker_private_kib"])
    estimated_gb = 1.5 * (fixed_kib + workers * per_worker_kib) / 1024**2 + 16
    while estimated_gb > 2048 and workers > 4:
        workers //= 2
        estimated_gb = 1.5 * (fixed_kib + workers * per_worker_kib) / 1024**2 + 16
    if estimated_gb > 2048:
        raise ValueError("Profile exceeds available node memory even with a bounded four-worker scan")
    cpu_seconds = sum(
        part["measured_cpu_seconds"] * part["reference_bytes"] / part["measured_bytes"]
        for part in profile["partitions"].values()
    )
    timing = profile["timing"]
    scan_seconds = (
        sum(
            part["measured_elapsed_seconds"] * part["reference_bytes"] / part["measured_bytes"]
            for part in profile["partitions"].values()
        )
        / workers
    )
    fixed_seconds = max(0, timing["elapsed_seconds"] - timing["worker_execution_seconds"])
    hours = max(2, math.ceil((1.8 * max(scan_seconds, cpu_seconds / workers) + fixed_seconds) / 3600 + 1))
    if hours > 42 * 24:
        raise ValueError("Measured full scan exceeds the CPU partition's maximum wall clock")
    memory_gb = max(128, 32 * math.ceil(estimated_gb / 32))
    return (
        Resources(workers, memory_gb, hours),
        workers,
        {
            "basis": "scheduling estimate from all uncovered queries and whole measured byte partitions; scientific coverage stays uncapped",
            "workers": workers,
            "estimated_allocation_gb": estimated_gb,
            "projected_scan_seconds": scan_seconds,
            "projected_cpu_seconds": cpu_seconds,
            "fixed_profile_seconds": fixed_seconds,
            "memory_margin": 1.5,
            "time_margin": 1.8,
        },
    )


@app.command("release")
def release_cli(
    parent: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    definition: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    generation: Annotated[str, typer.Option()],
    receipt: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Submit a completed preparation stage's concrete downstream dependency plan."""
    child = release_plan(parent, definition, generation)
    if receipt is not None:
        _write_new(
            receipt,
            {"status": "complete", "plan": _identity(child), "release": _identity(child.parent / "RELEASED.json")},
        )
    typer.echo(str(child))


def _taxonomy_scan_stages(root: Path, allocation: Resources, workers: int, history: dict) -> list[Stage]:
    """Keep the measured complete scan and its bounded reducer in one stage family."""
    taxonomy = "experiments.metaproteomics_explorations.figure5_taxonomy"
    for value in history.values():
        if isinstance(value, dict) and "path" in value:
            _validate_identity(value)
    cache_arguments = (
        "--previous-preparation",
        str(Path(history["preparation"]["path"]).parent),
        "--previous-scan",
        str(Path(history["scan"]["path"]).parent),
    )
    return [
        Stage(
            "taxonomy-map",
            ("-m", taxonomy, "map", "--run-root", str(root), "--workers", str(workers), *cache_arguments),
            ("taxonomy-profile",),
            allocation,
            (str(root / "taxonomy/scan/SCAN.json"),),
        ),
        Stage(
            "taxonomy-reduce",
            (
                "-m",
                taxonomy,
                "reduce",
                "--run-root",
                str(root),
                "--scratch-root",
                "{scratch}",
                "--threads",
                "32",
                "--memory-gb",
                "192",
            ),
            ("taxonomy-map",),
            Resources(32, 256, 2),
            (str(root / "taxonomy/COMPLETE.json"),),
        ),
    ]


def _taxonomy_artwork_stages(root: Path, source: Path) -> list[Stage]:
    """Build publication candidates from certified numerical reductions."""
    artwork = "experiments.metaproteomics_explorations.figure5_artwork"
    return [
        Stage(
            "main-artwork",
            (
                "-m",
                artwork,
                "render",
                "--run-root",
                str(root),
                "--results-root",
                str(root / "reporting/summary"),
                "--taxonomy-root",
                str(root / "taxonomy"),
                "--output",
                str(root / "artwork/main"),
                "--producer-root",
                str(source / "figure5_assets"),
            ),
            ("taxonomy-reduce", "aggregate"),
            Resources(4, 32, 2),
            (str(root / "artwork/main/COMPLETE.json"),),
            ("pypdf==6.19.0",),
        ),
        Stage(
            "workflow-artwork",
            (
                "-m",
                artwork,
                "workflow",
                "--run-root",
                str(root),
                "--taxonomy-root",
                str(root / "taxonomy"),
                "--output",
                str(root / "artwork/workflow"),
            ),
            ("taxonomy-reduce",),
            Resources(4, 32, 2),
            (str(root / "artwork/workflow/COMPLETE.json"),),
        ),
    ]


@app.command("release-taxonomy")
def release_taxonomy(
    parent: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    profile: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
) -> None:
    """Queue the complete reference scan and artwork after measured resource sizing."""
    measured = _read(profile)
    plan = _read(parent)
    root = Path(plan["run_root"])
    preparation = _identity(root / "taxonomy/preparation/PREPARATION.json")
    if any(measured["preparation"][key] != preparation[key] for key in preparation):
        raise ValueError("Taxonomy profile belongs to another prepared query population")
    if profile.resolve() != (root / "taxonomy/profile/PROFILE.json").resolve():
        raise ValueError("Taxonomy profile is outside its prepared run")
    allocation, workers, estimate = mapping_resources(measured)
    source = Path(_read(Path(plan["source_manifest"]["path"]))["source"])
    stages = _taxonomy_scan_stages(root, allocation, workers, measured["history"])
    stages.extend(_taxonomy_artwork_stages(root, source))
    directory = parent.parent / "taxonomy_release"
    directory.mkdir(exist_ok=True)
    definition = directory / "DEFINITION.json"
    specification = {
        "status": "complete",
        "profile": _identity(profile),
        "resource_estimate": estimate,
        "resources": asdict(allocation),
        "stages": [asdict(stage) for stage in stages],
    }
    if definition.exists():
        if _read(definition) != json.loads(json.dumps(specification)):
            raise ValueError("Taxonomy release already binds different inputs or resources")
    else:
        _write_new(definition, specification)
        definition.chmod(0o444)
    child = release_plan(parent, definition, "taxonomy")
    complete = {
        "status": "complete",
        "profile": _identity(profile),
        "resource_estimate": estimate,
        "plan": _identity(child),
        "submission": _identity(child.parent / "SUBMITTED.json"),
        "scientific_scope": "queued full coverage; profile itself provides no absence certificate",
    }
    certificate = directory / "COMPLETE.json"
    if certificate.exists():
        if _read(certificate) != complete:
            raise ValueError("Taxonomy release completion belongs to different submitted work")
    else:
        _write_new(certificate, complete)
    typer.echo(str(child))


@app.command()
def freeze(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    definition: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    generation: Annotated[str, typer.Option()],
) -> None:
    """Freeze tested producers and a concrete stage definition before submission."""
    if re.fullmatch(r"[a-zA-Z0-9_-]+", generation) is None:
        raise ValueError("Invalid pipeline generation name")
    specification = _read(definition)
    placement = Placement(specification["placement"]["partition"], tuple(specification["placement"]["nodes"]))
    external = {**search_prerequisites(run_root), **specification["external_dependencies"]}
    _ordered_stages(specification["stages"], external)
    destination = _run_provenance(run_root) / generation
    manifest = freeze_source(
        run_root, repository, destination, specification["assets"], tuple(specification["modules"])
    )
    plan = destination / "PLAN.json"
    _write_new(
        plan,
        {
            "status": "complete",
            "run_root": str(run_root.resolve()),
            "created_utc": datetime.now(UTC).isoformat(),
            "definition": _identity(definition),
            "source_manifest": _identity(manifest),
            "placement": asdict(placement),
            "external_dependencies": external,
            "external_certificates": specification["external_certificates"],
            "stages": specification["stages"],
            "logs": str(SHARED_ROOT.resolve() / "logs" / run_root.name / generation),
        },
    )
    plan.chmod(0o444)
    oracle_logs = SHARED_ROOT.resolve() / "logs" / run_root.name / generation / "oracle"
    oracle_logs.mkdir(parents=True, exist_ok=True)
    (destination / "source/logs").symlink_to(oracle_logs, target_is_directory=True)
    typer.echo(str(plan))


@app.command()
def submit(plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Queue a reviewed immutable stage plan using successful-job dependencies."""
    receipt = submit_plan(plan)
    typer.echo(
        json.dumps(
            {
                "status": receipt["status"],
                "receipt": str(plan.parent / "SUBMITTED.json"),
                "jobs": {name: value["job_id"] for name, value in receipt["jobs"].items()},
            },
            indent=2,
        )
    )


def _prerequisite_certificates(configuration: dict, plan: Path, names: list[str]) -> list[dict]:
    dependencies = []
    for name in names:
        if name in configuration["external_dependencies"]:
            if name.startswith("search-"):
                path = (
                    Path(configuration["run_root"])
                    / "searches"
                    / name.removeprefix("search-")
                    / "MATCHED_COMPLETE.json"
                )
            else:
                path = Path(configuration["external_certificates"][name])
        else:
            path = plan.parent / "stages" / name / "COMPLETE.json"
        value = _read(path)
        if value["status"] != "complete":
            raise ValueError(f"Scientific prerequisite is incomplete: {name}")
        if "populations" in configuration:
            _registered_report_certificate(
                path,
                configuration["populations"][name.removeprefix("validation-")],
                configuration["source_manifest"],
            )
        if "outputs" in value:
            for output in value["outputs"]:
                _validate_identity(output)
        dependencies.append(_identity(path))
    return dependencies


def _result_certificate(path: Path) -> dict:
    value = _read(path)
    profile = value.get("status") == "profile_complete" and value["scientific_complete"] is False
    if value.get("status") != "complete" and value.get("complete") is not True and not profile:
        raise ValueError(f"Stage did not publish a complete result certificate: {path}")
    return _identity(path)


@app.command()
def run_stage(
    plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[str, typer.Option()],
) -> None:
    """Run one frozen module and certify all its durable result records."""
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Figure 5 production stages require an sbatch allocation")
    submission = _read(plan.parent / "SUBMITTED.json")
    if submission["plan"] != _identity(plan):
        raise ValueError("Submitted stage plan changed or belongs to another generation")
    if submission["jobs"][stage]["job_id"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Stage is running in an allocation not owned by its submitted plan")
    configuration = _read(plan)
    _validate_identity(configuration["source_manifest"])
    manifest = _read(Path(configuration["source_manifest"]["path"]))
    source = Path(manifest["source"])
    if Path.cwd().resolve() != source or not Path(__file__).resolve().is_relative_to(source):
        raise ValueError("The stage imported its pipeline from a mutable checkout")
    for row in manifest["files"]:
        _validate_identity(row["snapshot"])
    selected = [row for row in configuration["stages"] if row["name"] == stage]
    if len(selected) != 1:
        raise ValueError("Stage is missing or repeated in its bound plan")
    row = selected[0]
    state = plan.parent / "stages" / stage
    state.mkdir(parents=True, exist_ok=True)
    if (state / "COMPLETE.json").exists():
        raise RuntimeError("Stage is already certified; use a new plan for recomputation")
    logger.remove()
    logger.add(sys.stdout)
    logger.add(state / "stage.log")
    started = datetime.now(UTC).isoformat()
    dependencies = _prerequisite_certificates(configuration, plan, row["needs"])
    logger.info("Starting {} with {} hardware threads on {}", stage, len(os.sched_getaffinity(0)), os.uname().nodename)
    os.environ["FIGURE5_STAGE"] = stage
    scratch = Path("/scratch")
    if not scratch.is_dir() or not os.access(scratch, os.W_OK | os.X_OK):
        scratch = SHARED_ROOT.resolve() / "tmp" / Path(configuration["run_root"]).name / stage
    substitutions = {"{scratch}": str(scratch), "{assets}": str(source / "figure5_assets"), "{plan}": str(plan)}
    arguments = [substitutions.get(value, value) for value in row["argv"]]
    _execute([sys.executable, *arguments], capture=False, cwd=source)
    outputs = [_result_certificate(Path(name)) for name in row["certificates"]]
    _write_new(
        state / "COMPLETE.json",
        {
            "status": "complete",
            "stage": stage,
            "plan": _identity(plan),
            "source_manifest": configuration["source_manifest"],
            "prerequisites": dependencies,
            "outputs": outputs,
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(),
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "hardware_threads": len(os.sched_getaffinity(0)),
            "execution_argv": arguments,
            "scratch_root": str(scratch),
        },
    )


@app.command()
def status(plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Show submitted job states and completed stage certificates."""
    configuration = _read(plan)
    receipt = _read(plan.parent / "SUBMITTED.json")
    jobs = ",".join(row["job_id"] for row in receipt["jobs"].values())
    result = _execute(["squeue", "-j", jobs, "-o", "%.18i %.36j %.10T %.12M %.24R"])
    typer.echo(result.stdout)
    for row in configuration["stages"]:
        complete = plan.parent / "stages" / row["name"] / "COMPLETE.json"
        if complete.exists():
            typer.echo(f"complete {row['name']}: {complete}")


if __name__ == "__main__":
    app()
