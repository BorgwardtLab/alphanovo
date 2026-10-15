"""Search prepared DDA databases with native reference digestion and intact AN peptides."""

import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dia_search import submitit_executor
from scripts.dda_search import fragpipe, native_hits, peptide_inputs, protein_assignments, splitter
from scripts.dda_search.fragpipe import (
    FragPipeRuntime,
    fragpipe_command,
    fragpipe_environment,
    prepare_acquisitions,
    read_fragpipe_manifest,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)
WORKFLOW_REQUIREMENTS = {
    "database.decoy-tag": "rev_",
    "msfragger.calibrate_mass": "0",
    "msfragger.num_enzyme_termini": "2",
    "msfragger.search_enzyme_name_1": "stricttrypsin",
    "msfragger.search_enzyme_cut_1": "KR",
    "msfragger.search_enzyme_nocut_1": "",
    "msfragger.search_enzyme_sense_1": "C",
    "msfragger.search_enzyme_name_2": "null",
    "msfragger.labile_search_mode": "off",
}
DATABASE_LINE = re.compile(r"^([ \t]*database\.db-path[ \t]*=)[^\r\n]*", re.MULTILINE)
INPUT_PATHS = ("target_decoy_fasta", "fragpipe_workflow", "fragpipe_manifest")
TOOL_PATHS = ("fragpipe", "tools_folder", "java_home", "msfragger")


def _workflow_fields(path: Path) -> tuple[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        contents = handle.read()
    fields = {}
    for line in contents.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() in fields:
            raise ValueError(f"Invalid or repeated FragPipe workflow field: {line}")
        fields[key.strip()] = value.strip()
    required = {
        *WORKFLOW_REQUIREMENTS,
        "database.db-path",
        "msfragger.run-msfragger",
        "msfragger.misc.slice-db",
        "msfragger.table.fix-mods",
        "msfragger.table.var-mods",
    }
    if required - fields.keys():
        raise ValueError(f"Frozen workflow lacks required fields: {sorted(required - fields.keys())}")
    for key, expected in WORKFLOW_REQUIREMENTS.items():
        if fields[key] != expected:
            raise ValueError(f"Intact DDA input requires {key}={expected}")
    if fields["msfragger.run-msfragger"] not in {"true", "false"}:
        raise ValueError("Frozen workflow must explicitly enable or disable MSFragger")
    if int(fields["msfragger.misc.slice-db"]) < 1:
        raise ValueError("Frozen workflow must request a positive database shard count")
    _validate_boundary_modifications(fields)
    return contents, fields


def _validate_boundary_modifications(fields: dict[str, str]) -> None:
    for name in ("fix", "var"):
        for entry in fields[f"msfragger.table.{name}-mods"].split(";"):
            if not entry.strip():
                continue
            mass, site, enabled, _ = (part.strip() for part in entry.split(","))
            if enabled not in {"true", "false"}:
                raise ValueError("Frozen modification table has an invalid enabled flag")
            if enabled == "false":
                continue
            if not math.isfinite(float(mass)):
                raise ValueError("Frozen modification table contains a nonfinite mass")
            if name == "var" and "]" in site:
                raise ValueError("Intact DDA input does not support protein C-terminal variable modifications")
            if name == "fix" and site in {"C-Term Protein", "X"} and float(mass) != 0:
                raise ValueError("Intact DDA input requires inert X and no protein C-terminal fixed modification")


def _validate_search_workflow(path: Path) -> None:
    _, fields = _workflow_fields(path)
    if fields["msfragger.run-msfragger"] != "true":
        raise ValueError("Fresh intact DDA inputs require msfragger.run-msfragger=true")


def _launcher_resources(launcher: DictConfig, ram_gb: int) -> tuple[int, int]:
    cpus = launcher.cpus_per_task
    memory = launcher.mem_gb
    if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1:
        raise ValueError("workflow.launcher.cpus_per_task must be a positive integer")
    if isinstance(memory, bool) or not isinstance(memory, (float, int)) or not math.isfinite(memory) or memory < 1:
        raise ValueError("workflow.launcher.mem_gb must provide at least one GB")
    if isinstance(ram_gb, bool) or not isinstance(ram_gb, int) or ram_gb < 1 or ram_gb >= memory:
        raise ValueError("tools.ram_gb must be a positive integer below workflow.launcher.mem_gb")
    if launcher.nodes != 1 or launcher.tasks_per_node != 1:
        raise ValueError("DDA search runs as one CPU task on one node")
    for key, value in launcher.items():
        if key in {"gpus_per_node", "gpus_per_task", "gres"} and value not in {None, 0, ""}:
            raise ValueError("DDA search requires a CPU launcher")
    if launcher.timeout_min <= 0 or launcher.max_num_timeout < 0:
        raise ValueError("DDA launcher time limits are invalid")
    return ram_gb, cpus


def _validate_output_locations(config: DictConfig, raw_files: list[Path], *, scratch_root: Path | None = None) -> None:
    stage = Path(config.paths.output_dir)
    if stage.exists():
        raise FileExistsError(f"Search output directory already exists: {stage}")
    protected = [
        *(Path(config.paths[name]).parent for name in INPUT_PATHS),
        *(path.parent for path in raw_files),
        Path(config.tools.fragpipe).parent,
        Path(config.tools.tools_folder),
        Path(config.tools.java_home),
        Path(config.tools.msfragger).parent,
    ]
    outputs = [stage, Path(config.workflow.launcher.submitit_folder).resolve()]
    if scratch_root is not None:
        outputs.append(scratch_root)
    for output in outputs:
        if "pool-mann-projects" in output.parts:
            raise ValueError("DDA outputs cannot enter the shared read-only pool-mann-projects tree")
        if any(output.is_relative_to(path) for path in protected):
            raise ValueError(f"DDA staging and outputs must be outside input and installed-tool directories: {output}")
    if Path(config.workflow.launcher.submitit_folder).resolve().is_relative_to(stage):
        raise ValueError("Submitit logs must be outside the new search output directory")


def validate_dda_search_inputs(config: DictConfig, *, scratch_root: Path | None = None) -> DictConfig:
    """Resolve required configuration and reject invalid inputs before submission.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Explicit input paths, installed tools and CPU launcher configuration.
    scratch_root : pathlib.Path or None, optional
        Optional directory for private acquisition and temporary-file staging.
        Its location is checked here; queued jobs check availability when starting.

    Returns
    -------
    omegaconf.DictConfig
        Independent configuration with resolved absolute paths.
    """
    values = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(values, dict):
        raise TypeError("DDA search configuration must be a mapping")
    resolved = OmegaConf.create(values)
    for name in (*INPUT_PATHS, "output_dir"):
        resolved.paths[name] = str(Path(resolved.paths[name]).expanduser().resolve())
    for name in TOOL_PATHS:
        resolved.tools[name] = str(Path(resolved.tools[name]).expanduser().resolve())
    files = [
        *(Path(resolved.paths[name]) for name in INPUT_PATHS),
        Path(resolved.tools.fragpipe),
        Path(resolved.tools.msfragger),
        *(Path(resolved.tools.java_home) / "bin" / name for name in ("java", "javac", "jar")),
    ]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Required DDA search input or executable is missing: {path}")
    for path in (Path(resolved.tools.tools_folder), Path(resolved.tools.java_home)):
        if not path.is_dir():
            raise NotADirectoryError(f"Required DDA tools directory is missing: {path}")
    for path in (
        Path(resolved.tools.fragpipe),
        *(Path(resolved.tools.java_home) / "bin" / name for name in ("java", "javac", "jar")),
    ):
        if not os.access(path, os.X_OK):
            raise PermissionError(f"DDA tool is not executable: {path}")
    _launcher_resources(resolved.workflow.launcher, resolved.tools.ram_gb)
    protein_assignments.validate_inventory_resources(
        workers=resolved.native_inventory.workers,
        heap_gb=resolved.native_inventory.heap_gb,
        native_threads=resolved.native_inventory.native_threads,
        cpus=resolved.workflow.launcher.cpus_per_task,
        memory_gb=resolved.workflow.launcher.mem_gb,
    )
    _validate_search_workflow(Path(resolved.paths.fragpipe_workflow))
    raw_files = read_fragpipe_manifest(Path(resolved.paths.fragpipe_manifest))
    _validate_output_locations(
        resolved, raw_files, scratch_root=None if scratch_root is None else scratch_root.expanduser().resolve()
    )
    peptide_inputs.validate_engine(Path(resolved.tools.msfragger))
    return resolved


def _input_bindings(config: DictConfig) -> dict[str, dict]:
    paths = {name: Path(config.paths[name]) for name in INPUT_PATHS}
    paths.update(
        fragpipe=Path(config.tools.fragpipe),
        msfragger=Path(config.tools.msfragger),
        adapter_source=peptide_inputs.ADAPTER_SOURCE,
        adapter_entrypoint_source=peptide_inputs.FRAGPIPE_ENTRYPOINT,
        peptide_input_source=Path(peptide_inputs.__file__),
        producer=Path(__file__),
        fragpipe_runtime_source=Path(fragpipe.__file__),
        assignment_source=Path(protein_assignments.__file__),
        assignment_files_producer=Path(protein_assignments.assignment_files.__file__),
        file_relations_producer=Path(protein_assignments.relations.__file__),
        splitter_source=Path(splitter.__file__),
    )
    paths.update({name: Path(config.tools.java_home) / "bin" / name for name in ("java", "javac", "jar")})
    paths.update(
        {
            f"acquisition_{number}": raw
            for number, raw in enumerate(read_fragpipe_manifest(Path(config.paths.fragpipe_manifest)))
        }
    )
    return {name: peptide_inputs.file_identity(path) for name, path in paths.items()}


def _validate_bindings(bindings: dict[str, dict]) -> None:
    for name, identity in bindings.items():
        peptide_inputs.validate_file_identity(identity, f"DDA search {name}")


def _write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


@contextmanager
def _search_logging(stage: Path) -> Iterator[None]:
    sinks = [logger.add(sys.stdout), logger.add(stage / "dda_search.log", mode="x")]
    try:
        yield
    except Exception:
        logger.exception("DDA search failed; workspace: {}", stage)
        raise
    finally:
        for sink in sinks:
            logger.remove(sink)


def _prepare_search(config: DictConfig, stage: Path, manifest: Path) -> tuple[list[str], dict, dict, Path, int]:
    ram_gb, configured_threads = _launcher_resources(config.workflow.launcher, config.tools.ram_gb)
    threads = len(os.sched_getaffinity(0)) if "SLURM_JOB_ID" in os.environ else configured_threads
    runtime = FragPipeRuntime(
        Path(config.tools.fragpipe), Path(config.tools.tools_folder), Path(config.tools.java_home), ram_gb, threads
    )
    database = peptide_inputs.prepare_database(
        Path(config.paths.target_decoy_fasta), stage / "database/target_decoy.faa"
    )
    adapter = peptide_inputs.build_adapter(runtime.java_home, Path(config.tools.msfragger), stage / "intact_adapter")
    adapter_identity = peptide_inputs.file_identity(adapter)
    contents, fields = _workflow_fields(Path(config.paths.fragpipe_workflow))
    rewritten, count = DATABASE_LINE.subn(lambda match: match[1] + database["path"], contents)
    if count != 1:
        raise ValueError("Frozen workflow must contain exactly one database.db-path line")
    workflow = stage / "search.workflow"
    with workflow.open("x", newline="", encoding="utf-8") as handle:
        handle.write(rewritten)
    command = fragpipe_command(runtime, adapter, workflow, manifest, stage)
    return command, database, adapter_identity, workflow, int(fields["msfragger.misc.slice-db"])


def _execute_search(config: DictConfig, bindings: dict[str, dict], *, scratch_root: Path | None = None) -> dict:
    stage = Path(config.paths.output_dir)
    if scratch_root is not None and not scratch_root.is_dir():
        raise NotADirectoryError(f"DDA scratch root is unavailable: {scratch_root}")
    stage.mkdir(parents=True, exist_ok=False)
    with (
        _search_logging(stage),
        (
            nullcontext(str(stage))
            if scratch_root is None
            else TemporaryDirectory(prefix=f"alphanovo-dda-{stage.name}-", dir=scratch_root)
        ) as directory,
    ):
        execution_root = Path(directory)
        manifest_identity, execution_inputs = prepare_acquisitions(
            Path(config.paths.fragpipe_manifest), stage, bindings, acquisition_dir=execution_root / "inputs"
        )
        manifest = Path(manifest_identity["path"])
        command, database, adapter_identity, workflow, parts = _prepare_search(config, stage, manifest)
        phases = fragpipe.execution_phases(command, workflow, stage)
        command = phases[0]["command"]
        java_home = Path(config.tools.java_home)
        environment = fragpipe_environment(java_home, stage, temporary_root=execution_root)
        _write_json(
            stage / "LAUNCH.json",
            {
                "inputs": bindings,
                "execution_inputs": execution_inputs,
                "execution_inputs_retained": scratch_root is None,
                "search_manifest": manifest_identity,
                "command": command,
                "phases": phases,
                "config": OmegaConf.to_container(config, resolve=True, throw_on_missing=True),
            },
        )
        logger.info("Searching DDA acquisitions with intact AlphaNovo peptides; workspace: {}", stage)
        _run_fragpipe_phases(phases, config, adapter_identity, environment, execution_inputs)
        parameters = stage / "fragger.params"
        protein_assignments.validate_assignment_certificate(
            stage,
            parameters,
            Path(adapter_identity["path"]),
            [Path(identity["path"]) for identity in execution_inputs.values()],
        )
        proofs = peptide_inputs.collect_index_proofs(
            stage, adapter=adapter_identity, parameters=parameters, database=database, parts=parts
        )
        _validate_bindings(bindings)
        _validate_bindings(execution_inputs)
        peptide_inputs.validate_file_identity(manifest_identity, "searched DDA acquisition manifest")
        peptide_inputs.validate_file_identity(database, "private encoded DDA database")
        peptide_inputs.validate_file_identity(adapter_identity, "searched intact adapter")
        _write_json(stage / "intact_index_proofs.json", {"adapter": adapter_identity, "proofs": proofs})
        outputs = _search_outputs(stage, workflow, phases, database, adapter_identity)
        completed = {
            "status": "complete",
            "inputs": bindings,
            "execution_inputs": execution_inputs,
            "execution_inputs_retained": scratch_root is None,
            "outputs": outputs,
            "command": command,
            "phases": phases,
        }
        _write_json(stage / "COMPLETE.json", completed)
        logger.info("DDA search and native index verification completed: {}", stage)
        return completed


def _search_outputs(stage: Path, workflow: Path, phases: list[dict], database: dict, adapter: dict) -> dict:
    outputs = {
        "search_manifest": peptide_inputs.file_identity(stage / "search.fp-manifest"),
        "search_database": database,
        "adapter": adapter,
        "workflow": peptide_inputs.file_identity(workflow),
        "search_workflow": phases[0]["workflow"],
        "parameters": peptide_inputs.file_identity(stage / "fragger.params"),
        "intact_index_proofs": peptide_inputs.file_identity(stage / "intact_index_proofs.json"),
        "assignment_proof": peptide_inputs.file_identity(stage / "NATIVE_ASSIGNMENTS.json"),
        "assignment_inventory": peptide_inputs.file_identity(stage / "native_assignment_inventory.jsonl"),
    }
    if len(phases) == 2:
        outputs["confidence_workflow"] = phases[1]["workflow"]
    for phase in phases:
        peptide_inputs.validate_file_identity(phase["workflow"], f"completed DDA {phase['phase']} workflow")
    return outputs


def _run_fragpipe_phases(
    phases: list[dict],
    config: DictConfig,
    adapter: dict,
    environment: dict[str, str],
    execution_inputs: dict[str, dict],
) -> None:
    stage = Path(config.paths.output_dir)
    raw_files = [Path(identity["path"]) for identity in execution_inputs.values()]
    with (stage / "fragpipe.log").open("x", encoding="utf-8") as log:
        for phase in phases:
            peptide_inputs.validate_file_identity(phase["workflow"], f"DDA {phase['phase']} workflow")
            phase_environment = environment.copy()
            if phase["phase"] == "native_search":
                phase_environment["ALPHANOVO_DDA_SEARCH_PHASE_ONLY"] = "1"
            subprocess.run(  # noqa: S603
                phase["command"], cwd=stage, env=phase_environment, stdout=log, stderr=subprocess.STDOUT, check=True
            )
            if phase["phase"] == "native_search":
                logger.info("Validating complete native PIN and pepXML ownership before confidence estimation")
                protein_assignments.normalize_native_outputs(
                    stage / "fragger.params",
                    Path(adapter["path"]),
                    Path(environment["JAVA_HOME"]),
                    stage,
                    raw_files=raw_files,
                    temporary_root=Path(environment["TMPDIR"]).parent,
                    inventory_workers=config.native_inventory.workers,
                    inventory_heap_gb=config.native_inventory.heap_gb,
                    inventory_native_threads=config.native_inventory.native_threads,
                )
                protein_assignments.validate_assignment_certificate(
                    stage, stage / "fragger.params", Path(adapter["path"]), raw_files
                )


def run_dda_search(config: DictConfig, *, scratch_root: Path | None = None) -> dict:
    """Run one configured DDA search in a new private output directory.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Prepared target/decoy FASTA, frozen workflow and acquisition manifest.
    scratch_root : pathlib.Path or None, optional
        Existing writable directory for temporary private acquisition copies and
        temporary files. Copies are checked before completion, then removed.

    Returns
    -------
    dict
        Completion record binding inputs, the executed adapter and native index proofs.
    """
    scratch_root = None if scratch_root is None else scratch_root.expanduser().resolve()
    resolved = validate_dda_search_inputs(config, scratch_root=scratch_root)
    return _execute_search(resolved, _input_bindings(resolved), scratch_root=scratch_root)


def _run_submitted_search(config: DictConfig, bindings: dict[str, dict], *, scratch_root: Path | None = None) -> dict:
    resolved = validate_dda_search_inputs(config, scratch_root=scratch_root)
    _validate_bindings(bindings)
    return _execute_search(resolved, bindings, scratch_root=scratch_root)


def submit_dda_search(config: DictConfig, *, scratch_root: Path | None = None) -> str:
    """Submit one validated CPU search through the DIA workflow's Submitit executor.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Complete search configuration and explicit SLURM resource allocation.
    scratch_root : pathlib.Path or None, optional
        Compute-node directory for private execution inputs and temporary files.
        Availability is checked by the submitted worker.

    Returns
    -------
    str
        Submitted SLURM job identifier.
    """
    scratch_root = None if scratch_root is None else scratch_root.expanduser().resolve()
    resolved = validate_dda_search_inputs(config, scratch_root=scratch_root)
    stage = Path(resolved.paths.output_dir)
    record_path = stage.with_name(stage.name + ".submission.json")
    if record_path.exists():
        raise FileExistsError(f"Search submission record already exists: {record_path}")
    bindings = _input_bindings(resolved)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "submitting",
        "inputs": bindings,
        "output_dir": str(stage),
        "scratch_root": None if scratch_root is None else str(scratch_root),
    }
    _write_json(record_path, record)
    try:
        executor = submitit_executor(resolved.workflow.launcher)
        job = executor.submit(_run_submitted_search, resolved, bindings, scratch_root=scratch_root)
    except Exception:
        record["status"] = "failed"
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        logger.exception("DDA search submission failed; record: {}", record_path)
        raise
    record.update(status="submitted", job_id=str(job.job_id))
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    logger.info("Submitted DDA search as SLURM job {}; record: {}", job.job_id, record_path)
    return str(job.job_id)


def _load_config(path: Path) -> DictConfig:
    config = OmegaConf.load(path)
    if not isinstance(config, DictConfig):
        raise TypeError("DDA search YAML must contain a mapping")
    return config


@app.command("run")
def run_cli(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    scratch_root: Annotated[Path | None, typer.Option("--scratch-root", file_okay=False)] = None,
) -> None:
    """Run a search from an explicit, fully resolved YAML configuration."""
    run_dda_search(_load_config(config), scratch_root=scratch_root)


@app.command("submit")
def submit_cli(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    scratch_root: Annotated[Path | None, typer.Option("--scratch-root", file_okay=False)] = None,
) -> None:
    """Submit a search from an explicit, fully resolved YAML configuration."""
    typer.echo(submit_dda_search(_load_config(config), scratch_root=scratch_root))


@app.command("reuse-native-hits")
def reuse_native_hits_cli(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    original_search: Annotated[Path, typer.Option("--original-search", exists=True, file_okay=False)],
    scratch_root: Annotated[Path | None, typer.Option("--scratch-root", file_okay=False)] = None,
) -> None:
    """Correct private native hit assignments and rerun the full confidence workflow."""
    resolved = validate_dda_search_inputs(_load_config(config), scratch_root=scratch_root)
    native_hits.run_native_hit_reuse(resolved, original_search, scratch_root=scratch_root)


if __name__ == "__main__":
    app()
