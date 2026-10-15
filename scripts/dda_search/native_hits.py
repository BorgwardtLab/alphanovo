"""Correct native protein assignments before rerunning the frozen confidence pipeline."""

import hashlib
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

from loguru import logger
from omegaconf import DictConfig, OmegaConf

from scripts.dda_search import fragpipe, peptide_inputs, protein_assignments
from scripts.dda_search.fragpipe import (
    FragPipeRuntime,
    fragpipe_command,
    fragpipe_environment,
    prepare_acquisitions,
    read_fragpipe_manifest,
)

COPY_CHUNK_BYTES = 8 * 1024 * 1024
INPUT_PATHS = ("target_decoy_fasta", "fragpipe_workflow", "fragpipe_manifest")
TOOL_PATHS = ("fragpipe", "tools_folder", "java_home", "msfragger")
SCHEMA = "dda_native_hit_reuse/v1"
EXECUTION = "native_hits_reused_msfragger_disabled"


def _write_json(path: Path, payload: dict) -> dict:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return peptide_inputs.file_identity(path)


def _fields(path: Path) -> tuple[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        contents = handle.read()
    fields = {}
    for line in contents.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() in fields:
            raise ValueError(f"Invalid or repeated configuration field in {path}: {line}")
        fields[key.strip()] = value.partition("#")[0].strip()
    if not fields:
        raise ValueError(f"Empty configuration file: {path}")
    return contents, fields


def _rewrite_fields(source: Path, destination: Path, replacements: dict[str, str]) -> dict:
    contents, original = _fields(source)
    if replacements.keys() - original.keys():
        raise ValueError(
            f"Required execution fields missing from {source}: {sorted(replacements.keys() - original.keys())}"
        )
    for key, value in replacements.items():
        pattern = re.compile(r"^([ \t]*" + re.escape(key) + r"[ \t]*=)[^\r\n]*", re.MULTILINE)
        contents, count = pattern.subn(lambda match: _replace_value(match, value), contents)
        if count != 1:
            raise ValueError(f"Require exactly one {key} execution field in {source}")
    with destination.open("x", newline="", encoding="utf-8") as handle:
        handle.write(contents)
    _, rewritten = _fields(destination)
    if {key: value for key, value in rewritten.items() if key not in replacements} != {
        key: value for key, value in original.items() if key not in replacements
    }:
        raise ValueError("Native-hit reuse changed scientific configuration fields")
    return {key: {"before": original[key], "after": rewritten[key]} for key in replacements}


def _replace_value(match: re.Match, value: str) -> str:
    original = match[0][len(match[1]) :]
    field, separator, comment = original.partition("#")
    leading_match = re.match(r"[ \t]*", field)
    trailing_match = re.search(r"[ \t]*$", field)
    assert leading_match is not None
    assert trailing_match is not None
    leading = leading_match[0]
    trailing = trailing_match[0]
    return match[1] + leading + value + trailing + separator + comment


def _metadata(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino


def _copy_file(source: Path, destination: Path, *, expected: dict | None = None) -> tuple[dict, dict]:
    before = _metadata(source)
    if expected is not None and before[:2] != (expected["size"], expected["mtime_ns"]):
        raise ValueError(f"Native-hit reuse source changed before copying: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        while chunk := input_handle.read(COPY_CHUNK_BYTES):
            output_handle.write(chunk)
            digest.update(chunk)
    if _metadata(source) != before:
        raise ValueError(f"Native-hit reuse source changed while copying: {source}")
    checksum = digest.hexdigest()
    if expected is not None and checksum != expected["sha256"]:
        raise ValueError(f"Native-hit reuse source hash changed: {source}")
    copied = destination.stat()
    if copied.st_size != before[0] or (copied.st_dev, copied.st_ino) == before[3:]:
        raise ValueError(f"Native-hit reuse requires an independent complete copy: {destination}")
    original = {"path": str(source.resolve()), "size": before[0], "mtime_ns": before[1], "sha256": checksum}
    private = {
        "path": str(destination.resolve()),
        "size": copied.st_size,
        "mtime_ns": copied.st_mtime_ns,
        "sha256": checksum,
    }
    return original, private


def _manifest_population(manifest: Path) -> list[dict]:
    raws = read_fragpipe_manifest(manifest)
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = [line.rstrip("\r\n").split("\t") for line in handle]
    population = []
    for raw, row in zip(raws, rows, strict=True):
        experiment = Path(row[1])
        if experiment.is_absolute() or ".." in experiment.parts or "\\" in row[1]:
            raise ValueError(f"Unsafe FragPipe experiment directory: {row[1]}")
        population.append({"run": raw.stem, "acquisition": raw, "experiment": experiment})
    return population


def _validate_original_inputs(config: DictConfig, complete: dict, launch: dict) -> None:
    if complete["status"] != "complete" or "execution" in complete:
        raise ValueError("Native-hit reuse requires a completed original native search")
    _validate_original_launch(complete, launch)
    for name in INPUT_PATHS:
        if str(Path(config.paths[name]).resolve()) != complete["inputs"][name]["path"]:
            raise ValueError(f"Native-hit reuse must preserve the original {name}")
    for name in TOOL_PATHS:
        if str(Path(config.tools[name]).resolve()) != str(Path(launch["config"]["tools"][name]).resolve()):
            raise ValueError(f"Native-hit reuse must preserve the original installed {name}")
    for name, identity in complete["inputs"].items():
        if not name.startswith("acquisition_"):
            peptide_inputs.validate_file_identity(identity, f"original native search {name}")


def _validate_original_launch(complete: dict, launch: dict) -> None:
    if launch["inputs"] != complete["inputs"] or launch["command"] != complete["command"]:
        raise ValueError("Original native launch and completion records disagree")
    if ("phases" in launch) != ("phases" in complete):
        raise ValueError("Original native launch and completion disagree about execution phases")
    if "phases" in complete and launch["phases"] != complete["phases"]:
        raise ValueError("Original native launch and completion bind different execution phases")


def _validate_original_outputs(original: Path, complete: dict) -> dict:
    outputs = complete["outputs"]
    for name in ("workflow", "parameters", "adapter", "search_manifest", "intact_index_proofs"):
        identity = outputs[name]
        if not Path(identity["path"]).resolve().is_relative_to(original):
            raise ValueError(f"Original native search artifact lies outside its workspace: {name}")
        peptide_inputs.validate_file_identity(identity, f"original native search {name}")
    _, workflow = _fields(Path(outputs["workflow"]["path"]))
    _, frozen = _fields(Path(complete["inputs"]["fragpipe_workflow"]["path"]))
    if {key: value for key, value in workflow.items() if key != "database.db-path"} != {
        key: value for key, value in frozen.items() if key != "database.db-path"
    }:
        raise ValueError("Original executed workflow differs from its frozen scientific workflow")
    if workflow["msfragger.run-msfragger"] != "true":
        raise ValueError("Original native search workflow did not run MSFragger")
    if Path(workflow["database.db-path"]).resolve() != Path(outputs["search_database"]["path"]):
        raise ValueError("Original executed workflow and native index database disagree")
    execution_workflow = _original_execution_workflow(original, complete, workflow)
    expected_paths = {
        "--workflow": str(execution_workflow),
        "--manifest": outputs["search_manifest"]["path"],
        "--workdir": str(original),
    }
    for flag, expected in expected_paths.items():
        command = complete["command"]
        if command.count(flag) != 1 or str(Path(command[command.index(flag) + 1]).resolve()) != expected:
            raise ValueError(f"Original native launch did not bind its recorded {flag} artifact")
    peptide_inputs.validate_index_proof_manifest(
        original,
        complete["command"],
        Path(outputs["parameters"]["path"]),
        outputs["search_database"],
        int(workflow["msfragger.misc.slice-db"]),
    )
    return workflow


def _original_execution_workflow(original: Path, complete: dict, workflow: dict[str, str]) -> Path:
    if "phases" not in complete:
        return Path(complete["outputs"]["workflow"]["path"])
    definitions = _native_phase_definitions(workflow)
    phases = complete["phases"]
    if [phase["phase"] for phase in phases] != [item[0] for item in definitions]:
        raise ValueError("Original native execution phase order or population changed")
    if complete["command"] != phases[0]["command"]:
        raise ValueError("Original native command differs from its search phase")
    for phase, (name, output, filename, expected_fields) in zip(phases, definitions, strict=True):
        path = original / filename
        if phase["workflow"] != complete["outputs"][output] or phase["workflow"]["path"] != str(path):
            raise ValueError(f"Original {name} phase workflow binding changed")
        peptide_inputs.validate_file_identity(phase["workflow"], f"original native {name} workflow")
        if _fields(path)[1] != expected_fields:
            raise ValueError(f"Original {name} phase changed scientific or execution fields")
        command = complete["command"].copy()
        if command.count("--workflow") != 1:
            raise ValueError("Original native phase command must bind one workflow")
        command[command.index("--workflow") + 1] = str(path)
        if phase["command"] != command:
            raise ValueError(f"Original {name} phase changed its command or acquisition population")
    return Path(phases[0]["workflow"]["path"])


def _native_phase_definitions(workflow: dict[str, str]) -> list[tuple]:
    flags = {key for key in workflow if ".run-" in key or ".run_" in key or key.startswith("run-")}
    if any(workflow[key] not in {"true", "false"} for key in flags):
        raise ValueError("Original execution workflow has a nonboolean execution flag")
    search = workflow | dict.fromkeys(flags, "false") | {"msfragger.run-msfragger": "true"}
    definitions = [("native_search", "search_workflow", "native-search.workflow", search)]
    if any(workflow[key] == "true" for key in flags if key != "msfragger.run-msfragger"):
        definitions.append(
            (
                "confidence",
                "confidence_workflow",
                "confidence.workflow",
                workflow | {"msfragger.run-msfragger": "false"},
            )
        )
    return definitions


def _original_search(config: DictConfig, original: Path) -> dict:
    complete_path, launch_path = original / "COMPLETE.json", original / "LAUNCH.json"
    complete_identity, launch_identity = (
        peptide_inputs.file_identity(complete_path),
        peptide_inputs.file_identity(launch_path),
    )
    complete = json.loads(complete_path.read_text())
    launch = json.loads(launch_path.read_text())
    _validate_original_inputs(config, complete, launch)
    workflow = _validate_original_outputs(original, complete)
    population = _manifest_population(Path(config.paths.fragpipe_manifest))
    acquisitions = {f"acquisition_{number}" for number in range(len(population))}
    if {key for key in complete["inputs"] if key.startswith("acquisition_")} != acquisitions:
        raise ValueError("Original native acquisition census disagrees with its manifest")
    for number, row in enumerate(population):
        if str(row["acquisition"]) != complete["inputs"][f"acquisition_{number}"]["path"]:
            raise ValueError("Native-hit reuse changed acquisition order or population")
    records = {
        "original_complete": complete_identity,
        "original_launch": launch_identity,
        "original_index_proofs": complete["outputs"]["intact_index_proofs"],
    }
    for name in ("original_complete", "original_launch"):
        peptide_inputs.validate_file_identity(records[name], name)
    return {
        "complete": complete,
        "records": records,
        "population": population,
        "workflow": workflow,
        "index_artifacts": _original_index_artifacts(complete),
    }


def _original_index_artifacts(complete: dict) -> list[dict]:
    manifest = json.loads(Path(complete["outputs"]["intact_index_proofs"]["path"]).read_text())
    identities = []
    for identity in manifest["proofs"]:
        peptide_inputs.validate_file_identity(identity, "original native index sidecar")
        proof = json.loads(Path(identity["path"]).read_text())
        identities.extend(
            (identity, *(proof[name] for name in ("engine", "producer", "parameters", "database", "cache")))
        )
    return identities


def _resolve_configuration(config: DictConfig, original: Path, scratch_root: Path | None) -> DictConfig:
    values = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(values, dict):
        raise TypeError("Native-hit reuse configuration must be a mapping")
    config = OmegaConf.create(values)
    for name in (*INPUT_PATHS, "output_dir"):
        config.paths[name] = str(Path(config.paths[name]).expanduser().resolve())
    for name in TOOL_PATHS:
        config.tools[name] = str(Path(config.tools[name]).expanduser().resolve())
    _validate_locations(config, original, scratch_root)
    _validate_resources(config)
    peptide_inputs.validate_engine(Path(config.tools.msfragger))
    return config


def _validate_locations(config: DictConfig, original: Path, scratch_root: Path | None) -> None:
    stage = Path(config.paths.output_dir)
    if stage.exists():
        raise FileExistsError(f"Native-hit reuse requires a new workspace: {stage}")
    raws = read_fragpipe_manifest(Path(config.paths.fragpipe_manifest))
    protected = [
        original,
        *(Path(config.paths[key]).parent for key in INPUT_PATHS),
        *(raw.parent for raw in raws),
        Path(config.tools.fragpipe).parent,
        Path(config.tools.tools_folder),
        Path(config.tools.java_home),
    ]
    for output in (stage, *(() if scratch_root is None else (scratch_root,))):
        if "pool-mann-projects" in output.parts or any(output.is_relative_to(path) for path in protected):
            raise ValueError(
                f"Native-hit reuse output must be outside every original input and installed tool tree: {output}"
            )
    if scratch_root is not None and not scratch_root.is_dir():
        raise NotADirectoryError(f"Native-hit reuse scratch root is unavailable: {scratch_root}")


def _validate_resources(config: DictConfig) -> None:
    cpus, memory = config.resources.cpus_per_task, config.resources.mem_gb
    if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1:
        raise ValueError("Native-hit reuse requires a positive CPU allocation")
    if isinstance(memory, bool) or not isinstance(memory, (int, float)) or not math.isfinite(memory):
        raise ValueError("Native-hit reuse requires finite allocated RAM")
    if (
        not isinstance(config.tools.ram_gb, int)
        or isinstance(config.tools.ram_gb, bool)
        or not 0 < config.tools.ram_gb < memory
    ):
        raise ValueError("FragPipe RAM must be positive and below allocated RAM")
    if config.resources.timeout_min <= 0:
        raise ValueError("Native-hit reuse requires a positive time allocation")
    protein_assignments.validate_inventory_resources(
        workers=config.native_inventory.workers,
        heap_gb=config.native_inventory.heap_gb,
        native_threads=config.native_inventory.native_threads,
        cpus=cpus,
        memory_gb=memory,
    )


def _stage_native_population(original: Path, stage: Path, population: list[dict]) -> list[dict]:
    expected = {row["run"] + suffix for row in population for suffix in (".pin", ".pepXML")}
    discovered = {name: [] for name in expected}
    for path in original.rglob("*"):
        if path.name in discovered and path.is_file():
            discovered[path.name].append(path)
    census = []
    for row in population:
        item = {"run": row["run"], "experiment": str(row["experiment"])}
        for kind, suffix in (("pin", ".pin"), ("pepxml", ".pepXML")):
            matches = discovered[row["run"] + suffix]
            source = original / row["experiment"] / (row["run"] + suffix)
            if len(matches) != 1 or matches[0] != source or not source.resolve().is_relative_to(original):
                raise ValueError(f"Missing or ambiguous original raw native {kind} for run {row['run']}: {matches}")
            destination = stage / source.relative_to(original)
            source_identity, private_identity = _copy_file(source, destination)
            item[kind] = {"original": source_identity, "private_input": private_identity}
        census.append(item)
    return census


def _stage_configuration(config: DictConfig, original: dict, stage: Path, threads: int) -> tuple[Path, Path, dict]:
    old = original["complete"]["outputs"]
    database = stage / "database/target_decoy.faa"
    database.parent.mkdir()
    database.symlink_to(Path(old["search_database"]["path"]))
    source_parameters = Path(old["parameters"]["path"])
    _, parameters = _fields(source_parameters)
    if Path(parameters["database_name"]).resolve() != database.resolve():
        raise ValueError("Original native parameters and index database disagree")
    if parameters["calibrate_mass"] != "0":
        raise ValueError("Native-hit reuse requires the frozen uncalibrated native scoring domain")
    parameter_path = stage / "fragger.params"
    parameter_changes = _rewrite_fields(
        source_parameters, parameter_path, {"database_name": str(database), "num_threads": str(threads)}
    )
    workflow_path = stage / "search.workflow"
    source_workflow = Path(config.paths.fragpipe_workflow)
    _, fields = _fields(source_workflow)
    if fields["msfragger.run-msfragger"] != "true":
        raise ValueError("Frozen source workflow must enable the original native search")
    replacements = {"database.db-path": str(database), "msfragger.run-msfragger": "false"}
    if "msfragger.num_threads" in fields:
        replacements["msfragger.num_threads"] = str(threads)
    workflow_changes = _rewrite_fields(source_workflow, workflow_path, replacements)
    return parameter_path, workflow_path, {"parameters": parameter_changes, "workflow": workflow_changes}


def _producer_bindings() -> dict:
    paths = {
        "producer": Path(__file__),
        "fragpipe_runtime_source": Path(fragpipe.__file__),
        "protein_assignment_source": Path(protein_assignments.__file__),
        "assignment_files_producer": Path(protein_assignments.assignment_files.__file__),
        "file_relations_producer": Path(protein_assignments.relations.__file__),
        "peptide_input_source": Path(peptide_inputs.__file__),
        "adapter_source": peptide_inputs.ADAPTER_SOURCE,
        "adapter_entrypoint_source": peptide_inputs.FRAGPIPE_ENTRYPOINT,
    }
    return {name: peptide_inputs.file_identity(path) for name, path in paths.items()}


def _validate_assignment_proof(stage: Path, audit: dict, census: list[dict]) -> dict:
    path = stage / "NATIVE_ASSIGNMENTS.json"
    if json.loads(path.read_text()) != audit:
        raise ValueError("Native assignment audit return value and recorded proof disagree")
    if audit["schema"] != "dda_native_assignments/v1" or audit["status"] != "complete" or audit["rows_dropped"] != 0:
        raise ValueError("Native assignment correction lacks a complete zero-row-loss proof")
    inventory = audit["inventory"]["offered_forms"]
    if not Path(inventory["path"]).is_relative_to(stage):
        raise ValueError("Native assignment offered-form inventory must be durable inside the new workspace")
    peptide_inputs.validate_file_identity(inventory, "native assignment offered-form inventory")
    if [item["run"] for item in audit["files"]] != [item["run"] for item in census]:
        raise ValueError("Native assignment correction changed the full raw population or order")
    for item, corrected in zip(census, audit["files"], strict=True):
        for kind in ("pin", "pepxml"):
            record = corrected[kind]
            if record["input"] != item[kind]["private_input"]:
                raise ValueError(f"Native assignment correction used a different raw {kind} input")
            if record["output"]["path"] != record["input"]["path"]:
                raise ValueError("Native assignment correction must replace only private raw files")
            if not record["counts"] or not record["score_fingerprint"]:
                raise ValueError("Native assignment correction lacks score and row preservation evidence")
            peptide_inputs.validate_file_identity(record["output"], f"corrected native {kind}")
            item[kind]["corrected"] = record["output"]
    return peptide_inputs.file_identity(path)


def _source_metadata(original: dict, census: list[dict]) -> dict[str, tuple]:
    identities = [
        *original["complete"]["inputs"].values(),
        *original["complete"]["outputs"].values(),
        *original["records"].values(),
        *original["index_artifacts"],
        *(item[kind]["original"] for item in census for kind in ("pin", "pepxml")),
    ]
    metadata = {}
    for identity in identities:
        state = _metadata(Path(identity["path"]))
        if state[:2] != (identity["size"], identity["mtime_ns"]):
            raise ValueError(f"Original native search changed before confidence rerun: {identity['path']}")
        metadata[identity["path"]] = state
    return metadata


def _validate_sources(original_metadata: dict, producers: dict) -> None:
    for path, metadata in original_metadata.items():
        if _metadata(Path(path)) != metadata:
            raise ValueError(f"Original native search changed during confidence rerun: {path}")
    for name, identity in producers.items():
        peptide_inputs.validate_file_identity(identity, f"native-hit reuse {name}")


def _finish_execution(
    stage: Path, original_metadata: dict, prepared: dict, execution_inputs: dict, population: list[dict]
) -> dict:
    _validate_sources(original_metadata, prepared["producers"])
    # The normalizer verifies database bytes; the source metadata and private
    # symlink checks detect changes without hashing the large FASTA again.
    for name, identity in prepared["outputs"].items():
        if name != "search_database":
            peptide_inputs.validate_file_identity(identity, f"native-hit reuse {name}")
    database = stage / "database/target_decoy.faa"
    if database.resolve(strict=True) != Path(prepared["outputs"]["search_database"]["path"]):
        raise ValueError("Native-hit reuse changed its read-only database binding")
    for item in prepared["population"]:
        for kind in ("pin", "pepxml"):
            peptide_inputs.validate_file_identity(item[kind]["corrected"], f"rescored corrected native {kind}")
    for identity in execution_inputs.values():
        peptide_inputs.validate_file_identity(identity, "native-hit reuse execution acquisition")
    if any(stage.rglob("*.pepindex")) or any(stage.rglob("*.pepindex.json")):
        raise ValueError("MSFragger created new scoring indexes during native-hit reuse")
    return _collect_reports(stage, prepared, population)


def _collect_reports(stage: Path, prepared: dict, population: list[dict]) -> dict:
    reports = {}
    _, fields = _fields(Path(prepared["outputs"]["workflow"]["path"]))
    if fields["phi-report.run-report"] == "true":
        for experiment in sorted({row["experiment"] for row in population}):
            for name in ("psm.tsv", "ion.tsv", "peptide.tsv"):
                path = stage / experiment / name
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Frozen confidence workflow did not produce its full report population: {path}"
                    )
                reports[str(path.relative_to(stage))] = peptide_inputs.file_identity(path)
    return reports


@contextmanager
def _logging(stage: Path) -> Iterator[None]:
    sinks = [logger.add(sys.stdout), logger.add(stage / "native_hit_reuse.log", mode="x")]
    try:
        yield
    except Exception:
        logger.exception("Native-hit reuse failed; original scoring files are preserved: {}", stage)
        raise
    finally:
        for sink in sinks:
            logger.remove(sink)


def _prepare_execution(
    config: DictConfig, original_path: Path, original: dict, stage: Path, execution_root: Path
) -> tuple[dict, dict]:
    producers = _producer_bindings()
    threads = len(os.sched_getaffinity(0)) if "SLURM_JOB_ID" in os.environ else config.resources.cpus_per_task
    runtime = FragPipeRuntime(
        Path(config.tools.fragpipe),
        Path(config.tools.tools_folder),
        Path(config.tools.java_home),
        config.tools.ram_gb,
        threads,
    )
    manifest, execution_inputs = prepare_acquisitions(
        Path(config.paths.fragpipe_manifest),
        stage,
        original["complete"]["inputs"],
        acquisition_dir=execution_root / "inputs",
    )
    census = _stage_native_population(original_path, stage, original["population"])
    original_metadata = _source_metadata(original, census)
    parameters, workflow, changes = _stage_configuration(config, original, stage, threads)
    adapter = peptide_inputs.build_adapter(runtime.java_home, Path(config.tools.msfragger), stage / "intact_adapter")
    audit = protein_assignments.normalize_native_outputs(
        parameters,
        adapter,
        runtime.java_home,
        stage,
        raw_files=[Path(identity["path"]) for identity in execution_inputs.values()],
        temporary_root=execution_root,
        inventory_workers=config.native_inventory.workers,
        inventory_heap_gb=config.native_inventory.heap_gb,
        inventory_native_threads=config.native_inventory.native_threads,
    )
    assignment_proof = _validate_assignment_proof(stage, audit, census)
    outputs = {
        "search_manifest": manifest,
        "parameters": peptide_inputs.file_identity(parameters),
        "workflow": peptide_inputs.file_identity(workflow),
        "adapter": peptide_inputs.file_identity(adapter),
        "assignment_proof": assignment_proof,
        "assignment_inventory": audit["inventory"]["offered_forms"],
        "search_database": original["complete"]["outputs"]["search_database"],
    }
    reuse = {
        "schema": SCHEMA,
        "status": "prepared",
        "execution": EXECUTION,
        "scoring_recomputed": False,
        "scientific_workflow_unchanged": True,
        "inputs": original["records"],
        "original_search_inputs": original["complete"]["inputs"],
        "original_search_outputs": original["complete"]["outputs"],
        "producers": producers,
        "outputs": outputs,
        "execution_changes": changes,
        "native_hit_population": census,
        "acquisition_count": len(execution_inputs),
        "rows_dropped": 0,
    }
    outputs["native_hit_reuse"] = _write_json(stage / "REUSED_NATIVE_SEARCH.json", reuse)
    command = fragpipe_command(runtime, adapter, workflow, Path(manifest["path"]), stage)
    environment = fragpipe_environment(runtime.java_home, stage, temporary_root=execution_root)
    prepared = {
        "producers": producers,
        "outputs": outputs,
        "population": census,
        "source_metadata": original_metadata,
        "command": command,
        "environment": environment,
        "changes": changes,
    }
    return prepared, execution_inputs


def _run_confidence(config: DictConfig, original: dict, stage: Path, prepared: dict, execution_inputs: dict) -> dict:
    _validate_sources(prepared["source_metadata"], prepared["producers"])
    inputs = {**original["complete"]["inputs"], **original["records"], **prepared["producers"]}
    retained = prepared["execution_inputs_retained"]
    launch = {
        "schema": SCHEMA,
        "execution": EXECUTION,
        "inputs": inputs,
        "outputs": prepared["outputs"],
        "execution_inputs": execution_inputs,
        "execution_inputs_retained": retained,
        "command": prepared["command"],
        "config": OmegaConf.to_container(config, resolve=True, throw_on_missing=True),
    }
    launch_identity = _write_json(stage / "LAUNCH.json", launch)
    logger.info("Rerunning frozen confidence estimation for {} acquisitions: {}", len(execution_inputs), stage)
    with (stage / "fragpipe.log").open("x", encoding="utf-8") as log:
        subprocess.run(  # noqa: S603
            prepared["command"],
            cwd=stage,
            env=prepared["environment"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    reports = _finish_execution(stage, prepared["source_metadata"], prepared, execution_inputs, original["population"])
    peptide_inputs.validate_file_identity(launch_identity, "native-hit reuse launch")
    completed = {
        "schema": SCHEMA,
        "status": "complete",
        "execution": EXECUTION,
        "scoring_recomputed": False,
        "inputs": inputs,
        "outputs": {**prepared["outputs"], "launch": launch_identity},
        "reports": reports,
        "native_hit_population": prepared["population"],
        "rows_dropped": 0,
        "execution_changes": prepared["changes"],
        "execution_inputs": execution_inputs,
        "execution_inputs_retained": retained,
        "command": prepared["command"],
    }
    _write_json(stage / "COMPLETE.json", completed)
    logger.info("Native-hit reuse and fresh confidence reports completed: {}", stage)
    return completed


def run_native_hit_reuse(config: DictConfig, original_search: Path, *, scratch_root: Path | None = None) -> dict:
    """Normalize the complete native-hit population and rerun confidence estimation.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Original canonical inputs and installed tools, a new output directory and
        explicit CPU, RAM and time resources. Scientific workflow fields must match.
    original_search : pathlib.Path
        Completed native search whose pinned, actually loaded indexes are verified.
    scratch_root : pathlib.Path or None, optional
        Existing private temporary-storage root for acquisition copies.

    Returns
    -------
    dict
        Completion certificate binding reused scores, corrected assignments and
        newly computed downstream reports. Original search artifacts are unmodified.
    """
    original_search = original_search.expanduser().resolve(strict=True)
    scratch_root = None if scratch_root is None else scratch_root.expanduser().resolve()
    config = _resolve_configuration(config, original_search, scratch_root)
    original = _original_search(config, original_search)
    stage = Path(config.paths.output_dir)
    stage.mkdir(parents=True, exist_ok=False)
    workspace = (
        nullcontext(str(stage))
        if scratch_root is None
        else TemporaryDirectory(prefix=f"dda-reuse-{stage.name}-", dir=scratch_root)
    )
    with _logging(stage), workspace as directory:
        prepared, execution_inputs = _prepare_execution(config, original_search, original, stage, Path(directory))
        prepared["execution_inputs_retained"] = scratch_root is None
        return _run_confidence(config, original, stage, prepared, execution_inputs)
