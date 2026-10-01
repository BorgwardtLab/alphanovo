"""Run matched four-injection searches with candidates discovered in all twelve runs."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.dda_search import FragPipeRuntime, fragpipe_command, fragpipe_environment
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_all_discovery_candidates as candidates
from experiments.metaproteomics_explorations import reinjection_crossfit as crossfit
from experiments.metaproteomics_explorations.pooled_comparison import _copy_verified
from experiments.metaproteomics_explorations.reinjection_provenance import start_workspace
from experiments.metaproteomics_explorations.reinjection_runtime import validate_search_runtime
from experiments.metaproteomics_explorations.validation import require as _require
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False)
CONDITION = "all_injection_discovery"


def _logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(path)


def _plan(root: Path, source_root: Path) -> dict:
    _require(
        root.resolve() != source_root.resolve() and (not root.resolve().is_relative_to(source_root.resolve())),
        "The original cross-fit experiment must remain read-only",
    )
    inputs = crossfit.frozen(source_root)
    return {
        "condition": CONDITION,
        "source_root": str(source_root.resolve()),
        "source_preflight": crossfit.identity(source_root / "preflight/COMPLETE.json"),
        "runtime": validate_search_runtime(source_root),
        "discovery_runs": sorted(row["run"] for row in inputs["runs"]),
        "evaluation_runs": {fold: value["heldout"] for fold, value in inputs["folds"].items()},
        "settings": inputs["settings"],
        "interpretation": "Matched identification yield, not an upper bound or an accuracy estimate",
    }


@app.command()
def prepare(root: Annotated[Path, typer.Option()], source_root: Annotated[Path, typer.Option()]) -> None:
    """Freeze all-injection discovery while preserving the original experiment.

    Parameters
    ----------
    root : Path
        New isolated output workspace.
    source_root : Path
        Completed immutable cross-fit experiment.
    """
    plan = _plan(root, source_root)
    marker = root / "provenance/PLAN.json"
    if marker.exists():
        _require(crossfit.load(marker) == plan, "Existing comparison belongs to different frozen inputs")
    else:
        crossfit.record(marker, plan)
    _logging(root / "logs/prepare.log")
    logger.info("Building all-injection candidates from complete physical-observation screening")
    database = candidates.build(root, source_root)
    logger.info("All-injection database complete: {}", database["outputs"]["decoys"]["path"])


def _prepare_search_inputs(*, database: dict, heldout: list[str], inputs: dict, runtime: dict, stage: Path) -> tuple:
    mzml_dir = stage / "inputs"
    mzml_dir.mkdir()
    for row in inputs["runs"]:
        if row["run"] in heldout:
            _copy_verified(row["mzml"], mzml_dir / Path(row["mzml"]["path"]).name)
    # A private database path also isolates engine-generated indexes and split files.
    search_database = stage / "database/matched_target_decoy.faa"
    search_database_identity = peptide_inputs.link_search_database(database["outputs"]["decoys"], search_database)
    adapter = peptide_inputs.build_adapter(
        Path(runtime["java_home"]), Path(runtime["tools"]["msfragger"]["path"]), stage / "intact_adapter"
    )
    manifest = stage / "evaluation.fp-manifest"
    with manifest.open("x") as handle:
        for run in heldout:
            handle.write(f"{mzml_dir / (run + '.mzML')}\t{dda.EXPERIMENT_NAME}\t\tDDA\n")
    workflow = stage / "evaluation.workflow"
    settings = dict(inputs["settings"]["workflow"])
    settings["database.db-path"] = str(search_database.resolve())
    workflow.write_text("\n".join(f"{key}={value}" for key, value in settings.items()) + "\n")
    workflow_identity, manifest_identity = crossfit.identity(workflow), crossfit.identity(manifest)
    return search_database_identity, adapter, workflow, manifest, workflow_identity, manifest_identity, settings


@app.command()
def search(
    root: Annotated[Path, typer.Option()],
    source_root: Annotated[Path, typer.Option()],
    fold: Annotated[str, typer.Option()],
    ram_gb: int = 160,
    *,
    resume: bool = False,
) -> None:
    """Search and independently rescore one original four-injection population.

    Parameters
    ----------
    root : Path
        Isolated all-injection experiment workspace.
    source_root : Path
        Immutable original cross-fit experiment.
    fold : str
        Original evaluation group, A, B or C.
    ram_gb : int
        FragPipe memory budget within the scheduler allocation.
    resume : bool
        Archive a provenance-compatible interrupted attempt before restarting.
    """
    _require(fold in crossfit.FOLDS and (not ram_gb < 1), "Unknown evaluation fold or invalid search memory budget")
    plan = _plan(root, source_root)
    _require(crossfit.load(root / "provenance/PLAN.json") == plan, "All-injection experiment inputs changed")
    _logging(root / f"logs/search_{fold}.log")
    inputs = crossfit.frozen(source_root)
    database = candidates.validate_database(root, source_root)
    database_identity = crossfit.identity(root / "database/COMPLETE.json")
    runtime = crossfit.load(Path(plan["runtime"]["path"]))
    heldout = inputs["folds"][fold]["heldout"]
    binding = {
        "source_preflight": plan["source_preflight"],
        "database": database_identity,
        "runtime": plan["runtime"],
        "condition": CONDITION,
        "fold": fold,
        "heldout_runs": heldout,
        "settings": inputs["settings"],
        "producer": crossfit.identity(Path(__file__)),
        "intact_adapter_source": crossfit.identity(peptide_inputs.ADAPTER_SOURCE),
    }
    stage = root / "searches" / fold
    if crossfit.complete(stage, binding):
        completed = crossfit.load(stage / "COMPLETE.json")
        peptide_inputs.validate_index_proof_manifest(
            stage,
            completed["command"],
            stage / "fragger.params",
            completed["outputs"]["search_database"],
            int(inputs["settings"]["workflow"]["msfragger.misc.slice-db"]),
        )
        logger.info("Search {} already complete with identical binding", fold)
        return
    start_workspace(stage, root, binding, resume=resume)
    search_database_identity, adapter, workflow, manifest, workflow_identity, manifest_identity, settings = (
        _prepare_search_inputs(database=database, heldout=heldout, inputs=inputs, runtime=runtime, stage=stage)
    )
    for item in inputs["tools"].values():
        crossfit.validate(item)
    search_runtime = FragPipeRuntime(
        dda.FRAGPIPE_BIN, dda.FRAGPIPE_ROOT / "tools", Path(runtime["java_home"]), ram_gb, len(os.sched_getaffinity(0))
    )
    command = fragpipe_command(search_runtime, adapter, workflow, manifest, stage)
    environment = fragpipe_environment(search_runtime.java_home, stage)
    crossfit.record(
        stage / "LAUNCH.json",
        {
            "binding": binding,
            "command": command,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
    )
    logger.info("Launching independent fold {} search over {} injections", fold, len(heldout))
    subprocess.run(command, cwd=stage, env=environment, check=True)  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
    crossfit.record(
        stage / "intact_index_proofs.json",
        {
            "adapter": crossfit.identity(adapter),
            "proofs": peptide_inputs.collect_index_proofs(
                stage,
                adapter=crossfit.identity(adapter),
                parameters=stage / "fragger.params",
                database=search_database_identity,
                parts=int(settings["msfragger.misc.slice-db"]),
            ),
        },
    )
    outputs = {
        name: crossfit.identity(stage / dda.EXPERIMENT_NAME / f"{name}.tsv") for name in ("psm", "ion", "peptide")
    }
    outputs["filter_log"] = crossfit.identity(stage / dda.EXPERIMENT_NAME / "filter.log")
    outputs["fragger_parameters"] = crossfit.identity(stage / "fragger.params")
    outputs["search_database"] = search_database_identity
    outputs["intact_index_proofs"] = crossfit.identity(stage / "intact_index_proofs.json")
    reported_runs = set(
        pd.read_csv(outputs["psm"]["path"], sep="\t", usecols=["Spectrum"])["Spectrum"].str.rsplit(".", n=3).str[0]
    )
    _require(bool(reported_runs.issubset(heldout)), "Search report contains foreign evaluation acquisitions")
    score_paths = sorted(
        path
        for path in stage.rglob("*")
        if path.is_file() and (path.suffix in {".pin", ".pepXML"} or "percolator" in path.name.lower())
    )
    _require(bool(any(path.suffix == ".pin" for path in score_paths)), "Missing retained target/decoy PIN scores")
    crossfit.record(stage / "raw_scores.json", {"files": [crossfit.identity(path) for path in score_paths]})
    outputs["raw_scores"] = crossfit.identity(stage / "raw_scores.json")
    for item in (
        workflow_identity,
        manifest_identity,
        database_identity,
        search_database_identity,
        binding["producer"],
        binding["intact_adapter_source"],
    ):
        crossfit.validate(item)
    _require(_plan(root, source_root) == plan, "Frozen scientific inputs or runtime changed during search")
    crossfit.record(
        stage / "COMPLETE.json",
        {
            "status": "complete",
            "condition": CONDITION,
            "binding": binding,
            "source_preflight": plan["source_preflight"],
            "database": database_identity,
            "runtime": plan["runtime"],
            "fold": fold,
            "heldout_runs": heldout,
            "settings": inputs["settings"],
            "workflow": workflow_identity,
            "manifest": manifest_identity,
            "outputs": outputs,
            "command": command,
        },
    )
    logger.info("Independent all-injection discovery search complete: {}", fold)


@app.command()
def submit(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    root: Annotated[Path, typer.Option()],
    source_root: Annotated[Path, typer.Option()],
    partition: str = "p.hpcl94c",
    cpus: int = 32,
    memory_gb: int = 200,
    hours: int = 24,
) -> None:
    """Submit three isolated searches concurrently as one SLURM array.

    Parameters
    ----------
    root : Path
        Prepared all-injection experiment workspace.
    source_root : Path
        Immutable original cross-fit experiment.
    partition : str
        SLURM CPU partition.
    cpus : int
        Requested CPUs per independent search.
    memory_gb : int
        Memory allocation per independent search, including runtime headroom.
    hours : int
        Wall-clock limit per search.
    """
    _require(
        not cpus < 1 and (not memory_gb <= 40) and (not hours < 1),
        "Search allocation must provide CPUs, time and runtime memory headroom",
    )
    plan = _plan(root, source_root)
    _require(crossfit.load(root / "provenance/PLAN.json") == plan, "All-injection experiment inputs changed")
    candidates.validate_database(root, source_root)
    binding = {
        "plan": crossfit.identity(root / "provenance/PLAN.json"),
        "database": crossfit.identity(root / "database/COMPLETE.json"),
    }
    stage = root / "submissions"
    start_workspace(stage, root, binding)
    repository = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-m",
        "experiments.metaproteomics_explorations.reinjection_all_discovery",
        "search",
        "--root",
        str(root.resolve()),
        "--source-root",
        str(source_root.resolve()),
        "--ram-gb",
        str(memory_gb - 40),
    ]
    script = stage / "search.sbatch"
    script.write_text(
        "#!/bin/bash -l\nset -euo pipefail\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1\n"
        f"cd {shlex.quote(str(repository))}\n"
        "folds=(A B C)\n" + shlex.join(command) + ' --fold "${folds[$SLURM_ARRAY_TASK_ID]}"\n'
    )
    submission = subprocess.run(  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
        [  # noqa: S607 -- cluster SLURM tools resolve from PATH
            "sbatch",
            "--parsable",
            "--array=0-2",
            f"--partition={partition}",
            f"--cpus-per-task={cpus}",
            f"--mem={memory_gb}G",
            f"--time={hours}:00:00",
            f"--output={stage}/slurm-%A_%a.log",
            str(script),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    crossfit.record(
        stage / "SUBMITTED.json",
        {
            "binding": binding,
            "job_id": submission.stdout.strip(),
            "script": crossfit.identity(script),
            "status": "submitted_not_complete",
            "command": command,
            "resources_per_batch": {"partition": partition, "cpus": cpus, "memory_gb": memory_gb, "hours": hours},
        },
    )
    typer.echo(submission.stdout.strip())


if __name__ == "__main__":
    app()
