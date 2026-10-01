"""Run unchanged reduction on disposable node-local NVMe and publish durable results."""

import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from types import FrameType

import typer

from experiments.metaproteomics_explorations.artifact_paths import TMP_ROOT
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False)
INPUTS = ("mapping.sqlite", "queries.tsv", "mass_profile.tsv")
METADATA = ("preparation.json", "scan.json")
TABLES = ("psm_maps.tsv", "peptide_maps.tsv")


def stop_on_signal(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(f"Interrupted by signal {signum}; disposable reduction must restart")


def _scratch_device(scratch_root: Path) -> str:
    executable = shutil.which("findmnt")
    if executable is None:
        raise FileNotFoundError("The system findmnt utility is required")
    return subprocess.run(  # noqa: S603 -- executable is the resolved system mount-inspection utility.
        [executable, "--noheadings", "--output", "SOURCE", "--target", str(scratch_root)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _publish_preparation(local: Path, output: Path, state: dict) -> None:
    report = runner.checked_preparation(local)
    for name in (*INPUTS, "prepare.log", "preparation.ingested.json"):
        shutil.copyfile(local / name, output / name)
    for name in INPUTS:
        record = runner.identity(output / name)
        if record["sha256"] != report["files"][name]["sha256"]:
            raise ValueError(f"Durable preparation publication changed {name}")
        report["files"][name] = record
    report["storage_execution"] = dict(state, phase="published")
    runner.write_json(output / "preparation.json", report)


def stage_inputs(source: Path, destination: Path) -> dict:
    preparation = runner.checked_preparation(source)
    destination.mkdir()
    for name in METADATA:
        shutil.copyfile(source / name, destination / name)
    for name in INPUTS:
        record = preparation["files"][name]
        runner.check_identity(record)
        shutil.copy2(source / name, destination / name)
        if runner.sha256(destination / name) != record["sha256"]:
            raise ValueError(f"NVMe staging changed {name}")
        runner.check_identity(record)
    print(f"NVMe inputs verified: {destination}", flush=True)
    return preparation


def publish(source: Path, local: Path, output: Path, state: dict) -> None:
    report = runner.read_json(local / "reduction.json")
    if not report["execution_complete"]:
        raise ValueError("Cannot publish incomplete reduction")
    for name in (*METADATA, "reduction.sqlite", "reduce.log", *TABLES):
        temporary = output / f"{name}.tmp"
        shutil.copyfile(local / name, temporary)
        temporary.replace(output / name)
    for name in INPUTS:
        (output / name).symlink_to((source / name).resolve())
    for name in TABLES:
        published = runner.identity(output / name)
        if published["sha256"] != report["files"][name]["sha256"]:
            raise ValueError(f"Durable publication changed {name}")
        report["files"][name] = published
    report["storage_execution"] = state
    runner.write_json(output / "reduction.json", report)


@app.command("reduce")
def main(
    source: Path = typer.Option(...),
    output: Path = typer.Option(...),
    scratch_root: Path = typer.Option(TMP_ROOT),
) -> None:
    """Reduce this explicitly bound AN+ cohort using configured scratch storage.

    Intermediate state is disposable. Completed tables and their database are
    copied to the configured durable output before its completion manifest.
    """
    job_id = os.environ["SLURM_JOB_ID"]
    source, output, scratch_root = source.resolve(), output.resolve(), scratch_root.resolve()
    scratch_root.mkdir(parents=True, exist_ok=True)
    mount = _scratch_device(scratch_root)
    if shutil.disk_usage(scratch_root).free < 100 * 2**30:
        raise ValueError("Scratch has less than 100 GiB free")
    output.mkdir(parents=True, exist_ok=False)
    scratch = Path(tempfile.mkdtemp(prefix=f"anchor-reduce-{os.getuid()}-{job_id}-", dir=scratch_root))
    (scratch / "tmp").mkdir()
    os.environ["SQLITE_TMPDIR"] = str(scratch / "tmp")
    signal.signal(signal.SIGTERM, stop_on_signal)
    signal.signal(signal.SIGINT, stop_on_signal)
    state_path = output / "nvme_execution.json"
    state = {
        "complete": False,
        "job_id": job_id,
        "source": str(source),
        "output": str(output),
        "scratch": str(scratch),
        "device": mount,
        "runner": runner.identity(runner.__file__),
        "launcher": runner.identity(__file__),
        "population": runner.POPULATION,
        "phase": "staging_full_inputs",
    }
    started = time.perf_counter()
    runner.write_json(state_path, state)
    runner.write_json(
        output / "reduction.json",
        {
            "execution_complete": False,
            "scientific_model": runner.MODEL,
            "schema": "anchor_mapping_reduction/v2",
            "population": runner.POPULATION,
        },
    )
    print(f"Using local NVMe {mount} at {scratch}", flush=True)
    try:
        state["phase"] = "staging_full_inputs"
        runner.write_json(state_path, state)
        local = scratch / "full"
        stage_inputs(source, local)
        state["phase"] = "full_reduction"
        runner.write_json(state_path, state)
        runner.reduce(output=local)
        state["phase"] = "publishing"
        runner.write_json(state_path, state)
        publish(source, local, output, dict(state))
        state.update(complete=True, phase="complete", elapsed_seconds=time.perf_counter() - started)
        print(f"NVMe reduction published: {output}", flush=True)
    except BaseException as error:
        state.update(error=f"{type(error).__name__}: {error}", elapsed_seconds=time.perf_counter() - started)
        raise
    finally:
        shutil.rmtree(scratch)
        state["scratch_removed"] = True
        runner.write_json(state_path, state)


@app.command("prepare")
def prepare(
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    evidence_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
    scratch_root: Path = typer.Option(TMP_ROOT),
    min_seed_length: int = typer.Option(1, min=1),
) -> None:
    """Prepare in configured scratch, then bind unchanged artifacts at durable paths."""
    job_id = os.environ["SLURM_JOB_ID"]
    output, scratch_root = output.resolve(), scratch_root.resolve()
    scratch_root.mkdir(parents=True, exist_ok=True)
    mount = _scratch_device(scratch_root)
    if shutil.disk_usage(scratch_root).free < 100 * 2**30:
        raise ValueError("Preparation requires scratch with at least 100 GiB free")
    runner.load_manifest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    scratch = Path(tempfile.mkdtemp(prefix=f"anchor-prepare-{os.getuid()}-{job_id}-", dir=scratch_root))
    (scratch / "tmp").mkdir()
    os.environ["SQLITE_TMPDIR"] = str(scratch / "tmp")
    signal.signal(signal.SIGTERM, stop_on_signal)
    signal.signal(signal.SIGINT, stop_on_signal)
    state = {
        "complete": False,
        "job_id": job_id,
        "device": mount,
        "scratch": str(scratch),
        "output": str(output),
        "population": runner.POPULATION,
        "phase": "preparing",
        "runner": runner.identity(runner.__file__),
        "launcher": runner.identity(__file__),
    }
    state_path = output / "nvme_preparation.json"
    runner.write_json(state_path, state)
    local = scratch / "mapping"
    started = time.perf_counter()
    try:
        runner.prepare(
            evidence_dir=evidence_dir.resolve(),
            output=local,
            manifest=manifest.resolve(),
            min_seed_length=min_seed_length,
        )
        _publish_preparation(local, output, state)
        state.update(complete=True, phase="complete")
    except BaseException as error:
        state.update(error=f"{type(error).__name__}: {error}", phase="failed")
        raise
    finally:
        # Preserve a recoverable, same-cohort ingestion checkpoint on failure.
        if not state["complete"] and (local / "preparation.ingested.json").exists():
            for name in ("mapping.sqlite", "mapping.sqlite-journal", "preparation.ingested.json", "prepare.log"):
                if (local / name).exists():
                    shutil.copyfile(local / name, output / name)
            state["recovery"] = "Run anchor_mapping_finalize with this output, evidence directory and manifest"
        shutil.rmtree(scratch)
        state.update(scratch_removed=True, elapsed_seconds=time.perf_counter() - started)
        runner.write_json(state_path, state)


if __name__ == "__main__":
    app()
