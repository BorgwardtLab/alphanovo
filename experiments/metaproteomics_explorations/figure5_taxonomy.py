"""Rebuild Figure 5 taxonomy from the accepted intact-peptide search population."""

import csv
import hashlib
import json
import os
import resource
import shutil
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils import anchor_bag_matcher, entrapment, mass_equivalent, peptides
from alphanovo.utils.entrapment import passes_percolator_probability
from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import package_mapping_figures as figure_data
from experiments.metaproteomics_explorations import package_mapping_incremental as incremental
from experiments.metaproteomics_explorations import package_mapping_pooled as pooled
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as reducer
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations.artifact_paths import FIGURE_SUMMARY, OUTPUT_ROOT
from outputs import anchor_mapping_evidence as evidence
from outputs import anchor_mapping_runner as runner
from outputs.anchor_mapping_inputs import ACCEPTANCE

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
DEFAULT_REFERENCE_PREPARATION = OUTPUT_ROOT / "package_mapping_pooled_20260924T074608Z/preparation"
DEFAULT_FOOD_CATALOGUE = FIGURE_SUMMARY / "foods/FOOD_CATALOGUE.json"
OBSERVATION_COLUMNS = (
    "search_name",
    "spectrum",
    "run",
    "scan",
    "charge",
    "sequence",
    "normalized_sequence",
    "assigned_modifications",
    "calculated_mass",
    "observed_mass",
    "precursor_mz",
    "retention",
    "protein_start",
    "primary_protein",
    "accepted",
    "target",
    "primary_appended_assignment",
    "primary_reference_assignment",
    "primary_unresolved_assignment",
    "psm_raw",
)
FOOD_COLUMNS = (
    "food_group",
    "food_name",
    "species_taxid",
    "species",
    "catalogue_peptides",
    "appended_peptides",
    "total_peptides",
)
OUTPUTS = {
    "peptide_lca": "fig5_peptide_lca.parquet",
    "identifications_by_run": "fig5_identifications_by_run.parquet",
    "peptides_by_run": "peptides_by_run.parquet",
    "species_contributions": "fig5_species_contributions.csv",
    "species_contributions_by_run": "fig5_species_contributions_by_run.csv",
    "mapping_by_assignment": "mapping_by_assignment.csv",
    "food_counts": "food_counts.csv",
    "food_catalogue": "food_catalogue.csv",
}


def _root(run_root: Path, output: Path | None) -> Path:
    return (run_root / "taxonomy" if output is None else output).resolve()


def _content(record: dict) -> tuple[str, int]:
    return record["sha256"], record["size"]


def _reporting(run_root: Path, checks: queries._Identities) -> tuple[dict, dict, dict]:
    prepared_path = run_root / "PREPARED.json"
    prepared = runner.read_json(prepared_path)
    if prepared["status"] != "complete":
        raise ValueError("Figure 5 taxonomy requires completed frozen search preparation")
    completion_path = run_root / "reporting/pooled/COMPLETE.json"
    completion = runner.read_json(completion_path)
    if completion["schema"] != "figure5_intact_results/v1" or completion["status"] != "complete":
        raise ValueError("Figure 5 taxonomy requires completed native search reporting")
    if completion["inputs"]["prepared"] != runner.identity(prepared_path):
        raise ValueError("Native reporting belongs to another search preparation")
    checks.checked(runner.identity(prepared_path))
    checks.checked(runner.identity(completion_path))
    for record in completion["inputs"]["search_reports"].values():
        checks.checked(record)
    for label in ("pooled_cohort", "pooled_observations"):
        checks.checked(completion["outputs"][label])
    searches = [search for search in prepared["searches"] if search["name"] == "pooled_augmented"]
    if len(searches) != 1:
        raise ValueError("Figure 5 taxonomy requires exactly one pooled augmented search")
    checks.checked(searches[0]["config"])
    return prepared, completion, searches[0]


def _reference_template(path: Path, search: dict, checks: queries._Identities) -> tuple[dict, dict]:
    path = path / "PREPARATION.json" if path.is_dir() else path
    template = runner.read_json(path)
    if (
        template["schema"] != "package_mapping_preparation/v1"
        or template["complete"] is not True
        or template["scientific_model"] != queries.MODEL
        or template["policy"] != queries.POLICY
    ):
        raise ValueError("Reference definition is not a complete canonical package mapping preparation")
    checks.checked(template["cohort_input_manifest"])
    historical_inputs = runner.read_json(template["cohort_input_manifest"]["path"])
    original = historical_inputs["searches"]["uhgp90"]
    for current, historical in (
        (search["originals"]["source_completion"], original["completion"]),
        (search["native_parameters"], original["fragger_params"]),
    ):
        if _content(current) != _content(historical):
            raise ValueError("Relaunched pooled search differs from the canonical reference lineage")
        checks.checked(current)
    binding = template["catalogue_binding"]
    if sorted(search["run_stems"]) != binding["canonical_runs"]:
        raise ValueError("Native pooled search differs from the canonical taxonomy cohort")
    checker = runner.identity(binding["component_checker"]["path"])
    if _content(checker) != _content(binding["component_checker"]):
        raise ValueError("Historical catalogue component checker source bytes changed")
    checks.checked(checker)
    template["catalogue_binding"] = {
        **binding,
        "component_checker": checker,
        "historical_component_checker": binding["component_checker"],
        "component_checker_source_equivalence": "Exact source SHA256 and size; historical manifest remains unchanged.",
    }
    if [_content(record) for record in binding["components"]] != [
        _content(template["references"][name]) for name in ("uhgp90", "human", "crap")
    ]:
        raise ValueError("Canonical catalogue components differ from the taxonomy references")
    for record in (*template["references"].values(), *template["auxiliary_taxonomy"].values()):
        checks.checked(record, digest=False)
    return template, runner.identity(path)


def _annotation_profile(template: dict, settings: dict, checks: queries._Identities) -> tuple[dict, dict]:
    inputs = runner.read_json(template["cohort_input_manifest"]["path"])
    sidecar_identity = inputs["run_evidence"][template["catalogue_binding"]["canonical_runs"][0]]["sidecar"]
    sidecar = runner.read_json(checks.checked(sidecar_identity))
    if sidecar["complete"] is not True or sidecar["sampled"] is not False:
        raise ValueError("Canonical annotation profile is not bound to complete unsampled evidence")
    profile = sidecar["profile"]
    runner.validate_profile(profile, runner.mass_profile())
    configuration_identity = runner.identity(evidence.FRAGMENT_CONFIGURATION)
    configuration = runner.read_json(evidence.FRAGMENT_CONFIGURATION)
    if configuration["schema"] != "anchor_annotation_configuration/v1":
        raise ValueError("Canonical fragment annotation configuration has an unsupported schema")
    source_identity = runner.identity(configuration["source"]["path"])
    if _content(source_identity) != _content(configuration["source"]):
        raise ValueError("Frozen fragment annotation producer source bytes changed")
    required = {
        "fragment_types": configuration["fragment_types"],
        "fragment_ppm": 20.0,
        "fragment_intensity_threshold": 0.0,
        "calculated_mass_tolerance_da": evidence.CALCULATED_MASS_TOLERANCE_DA,
        "search_settings": {
            key: value for key, value in settings.items() if key not in {"database_name", "num_threads"}
        },
    }
    if any(profile[key] != value for key, value in required.items()):
        raise ValueError("Frozen search chemistry or fragment annotation profile differs from the canonical evidence")
    checks.checked(configuration_identity)
    checks.checked(source_identity)
    return profile, {
        "canonical_evidence": sidecar_identity,
        "canonical_fragment_configuration": configuration_identity,
        "fragment_configuration_source": source_identity,
        "source_equivalence": "Exact source SHA256 and size; historical metadata remains unchanged.",
    }


def _taxonomy_observation(row: dict, runs: set[str], mzml: dict) -> tuple[str, str, dict]:
    run, sequence = row["run"], row["sequence"]
    if run not in runs or row["accepted"] is not True or row["target"] is not True:
        raise ValueError("Pooled taxonomy contains an unaccepted, decoy or out-of-cohort observation")
    appended = row["primary_appended_assignment"]
    reference = row["primary_reference_assignment"]
    if row["primary_unresolved_assignment"] or not (appended or reference):
        raise ValueError(f"Unresolved primary ownership for {row['spectrum']} / {row['primary_protein']}")
    source = "appended" if appended else "catalogue"
    if pooled._source_from_protein(row["primary_protein"]) != source:
        raise ValueError("Primary protein and verified native source assignment disagree")
    norm = peptides.normalize_peptide_sequence(sequence)
    if norm != row["normalized_sequence"]:
        raise ValueError("Pooled observation normalization changed")
    spectrum = row["spectrum"]
    parts = spectrum.rsplit(".", 3)
    if (
        len(parts) != 4
        or parts[0] != run
        or int(parts[1]) != row["scan"]
        or int(parts[2]) != row["scan"]
        or int(parts[3]) != row["charge"]
    ):
        raise ValueError("Pooled spectrum/run/scan/charge identity changed")
    raw = json.loads(row["psm_raw"])
    if not passes_percolator_probability(raw["Probability"]):
        raise ValueError("Pooled taxonomy observation fails the accepted PSM probability threshold")
    values = {
        "Spectrum": spectrum,
        "Spectrum File": mzml[run]["path"],
        "Peptide": sequence,
        "Peptide Length": len(sequence),
        "Charge": row["charge"],
        "Protein": row["primary_protein"],
        "Assigned Modifications": row["assigned_modifications"],
        "Calibrated Observed Mass": row["observed_mass"],
        "Calculated Peptide Mass": row["calculated_mass"],
        "Observed M/Z": row["precursor_mz"],
        "Retention": row["retention"],
        "Protein Start": row["protein_start"],
        "Probability": raw["Probability"],
    }
    return source, norm, values


def _stream_observations(
    record: dict, runs: list[str], mzml: dict[str, dict], output: Path, search_name: str
) -> tuple[dict, dict]:
    output.mkdir()
    run_set = set(runs)
    per_run = {run: pooled._new_counts() for run in runs}
    cohort = pooled._new_counts()
    columns = sorted(evidence.PSM_COLUMNS | {"Probability"})
    census_schema = pa.schema([("run", pa.string()), ("spectrum", pa.string())])
    with TemporaryDirectory(prefix="taxonomy-spectrum-census-") as scratch:
        with ExitStack() as stack:
            census = stack.enter_context(pq.ParquetWriter(Path(scratch) / "spectrum_census.parquet", census_schema))
            writers = {}
            for run in runs:
                stream = stack.enter_context((Path(scratch) / f"{run}.tsv").open("x", newline=""))
                writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writers[run] = writer
            parquet = pq.ParquetFile(record["path"])
            for batch in parquet.iter_batches(batch_size=8192, columns=list(OBSERVATION_COLUMNS)):
                census_rows = []
                for row in batch.to_pylist():
                    if row["search_name"] != search_name:
                        continue
                    source, norm, values = _taxonomy_observation(row, run_set, mzml)
                    run = row["run"]
                    census_rows.append({"run": run, "spectrum": row["spectrum"]})
                    writers[run].writerow(values)
                    for counts in (per_run[run], cohort):
                        counts[source]["accepted"] += 1
                        counts[source]["members"].add(norm)
                census.write_table(pa.Table.from_pylist(census_rows, schema=census_schema))
        ordered = files.external_sort(
            Path(scratch) / "spectrum_census.parquet",
            Path(scratch) / "ordered.parquet",
            ("run", "spectrum"),
            memory_bytes=256 * 1024**2,
        )
        previous = None
        for row in files.scan_rows(ordered):
            key = row["run"], row["spectrum"]
            if key == previous:
                raise ValueError("Pooled taxonomy has duplicate accepted spectrum owners")
            previous = key
        for run in runs:
            files._publish(Path(scratch) / f"{run}.tsv", output / f"{run}.tsv", exclusive=True)
    return per_run, cohort


def _validate_cohort(record: dict, cohort: dict, per_run: dict) -> None:
    expected = {}
    parquet = pq.ParquetFile(record["path"])
    for batch in parquet.iter_batches(
        batch_size=8192,
        columns=[
            "normalized_sequence",
            "any_appended_primary",
            "any_reference_primary",
            "reference_only_primary",
            "unknown_primary",
            "runs",
        ],
    ):
        for row in batch.to_pylist():
            norm = row["normalized_sequence"]
            if norm in expected or row["unknown_primary"]:
                raise ValueError("Pooled cohort has duplicated or unresolved peptide ownership")
            if not row["reference_only_primary"] == (row["any_reference_primary"] and not row["any_appended_primary"]):
                raise ValueError("Pooled cohort reference-only assignment contradicts any-AN precedence")
            expected_runs = sorted(
                run
                for run, counts in per_run.items()
                if norm in counts["catalogue"]["members"] or norm in counts["appended"]["members"]
            )
            if sorted(json.loads(row["runs"])) != expected_runs:
                raise ValueError("Pooled cohort run memberships differ from the accepted observation census")
            expected[norm] = row["any_reference_primary"], row["any_appended_primary"]
    observed = {
        norm: (norm in cohort["catalogue"]["members"], norm in cohort["appended"]["members"])
        for norm in cohort["catalogue"]["members"] | cohort["appended"]["members"]
    }
    if expected != observed or not per_run:
        raise ValueError("Pooled peptide cohort differs from the complete accepted observation census")


def prepare(  # noqa: PLR0913 -- explicit bound inputs and allocation controls
    run_root: Path,
    output: Path | None = None,
    *,
    reference_preparation: Path = DEFAULT_REFERENCE_PREPARATION,
    workers: int = 48,
    batch_size: int = 256,
    progress_seconds: float = 60,
) -> dict:
    """Prepare complete package queries from fresh accepted PSMs and original peaks.

    Parameters
    ----------
    run_root, output : pathlib.Path
        Frozen relaunch root and optional taxonomy destination.
    reference_preparation : pathlib.Path
        Canonical completed preparation supplying immutable reference definitions.
    workers, batch_size : int
        Allocated physical CPUs and maximum observations per annotation batch.
    progress_seconds : float
        Logging heartbeat interval.

    Returns
    -------
    dict
        Complete package-query preparation binding the new reporting population.
    """
    if batch_size < 1:
        raise ValueError("Annotation batch_size must be positive")
    started = time.perf_counter()
    cpus = pooled._physical_cpus(workers)
    output = _root(run_root, output)
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "prepare.log")
    preparation_directory = output / "preparation"
    preparation_directory.mkdir()
    checks = queries._Identities()
    _search_preparation, reporting, search = _reporting(run_root, checks)
    template, template_identity = _reference_template(reference_preparation, search, checks)
    runs = search["run_stems"]
    if len(runs) != len(set(runs)) or len(runs) != search["runs"]:
        raise ValueError("Pooled search run census is invalid")
    mzml = {
        Path(record["path"]).stem: record
        for name, record in search["frozen_inputs"].items()
        if name.startswith("acquisition_")
    }
    if set(mzml) != set(runs):
        raise ValueError("Frozen raw acquisitions do not cover the pooled cohort exactly")
    for record in mzml.values():
        checks.checked(record, digest=False)
    parameters = checks.checked(search["native_parameters"])
    settings = evidence.read_settings(parameters)
    for key, value in evidence.EXPECTED_PARAMS.items():
        if settings[key] != value:
            raise ValueError(f"Unsupported frozen taxonomy chemistry: {key}={settings[key]}")
    profile, annotation_binding = _annotation_profile(template, settings, checks)
    per_run, cohort = _stream_observations(
        reporting["outputs"]["pooled_observations"], runs, mzml, output / "accepted_by_run", search["name"]
    )
    _validate_cohort(reporting["outputs"]["pooled_cohort"], cohort, per_run)
    assignment = pooled._assignment("AN+", "uhgp90", cohort)
    population = {
        "kind": "anplus_identifications",
        "search_arm": "uhgp90",
        "peptide_count": assignment["distinct_normalized_sequences"],
        "accepted_psms": assignment["accepted_spectra"],
        "catalogue_psms": assignment["basis_spectra"],
        "appended_psms": assignment["appended_spectra"],
    }
    membership_identity, query_identity = pooled._write_memberships(output, runs, per_run, cohort)
    reporting_identity = runner.identity(run_root / "reporting/pooled/COMPLETE.json")
    search_bindings = {
        "anplus_workflow": search["frozen_inputs"]["fragpipe_workflow"],
        "anplus_fragger_params": search["native_parameters"],
        "anplus_completion": reporting["inputs"]["search_reports"]["pooled_augmented"],
        "anplus_configuration": search["config"],
        "effective_settings": profile["search_settings"],
        "annotation": annotation_binding,
    }
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    results = pooled._annotate_all(
        output,
        runs,
        per_run,
        population,
        output / "accepted_by_run",
        mzml,
        profile,
        search_bindings,
        workers,
        cpus,
        batch_size,
        progress_seconds,
    )
    graph_files, prepared_population, forms, query_counts = pooled._build_graph(
        preparation_directory,
        results,
        profile,
        population,
        progress_seconds,
    )
    checks.unchanged()
    inputs_path = output / "INPUTS.json"
    runner.write_json(
        inputs_path,
        {
            "schema": "figure5_intact_taxonomy_inputs/v1",
            "scientific_model": queries.MODEL,
            "acceptance": ACCEPTANCE,
            "population": population,
            "queries": query_identity,
            "evidence": membership_identity,
            "native_results": reporting_identity,
            "prepared_searches": runner.identity(run_root / "PREPARED.json"),
            "pooled_cohort": reporting["outputs"]["pooled_cohort"],
            "pooled_observations": reporting["outputs"]["pooled_observations"],
            "run_memberships": pooled._run_memberships(per_run),
            "run_evidence": {
                item["sample"]: {"evidence": item["evidence"], "sidecar": item["sidecar"]} for item in results
            },
            "raw_acquisitions": mzml,
            "search_settings": search_bindings,
            "membership_semantics": "Verified intact native primary ownership; any appended-primary observation takes normalized-peptide precedence within AN+.",
            "producer": runner.identity(__file__),
        },
    )
    producers = {
        "figure5_taxonomy": runner.identity(__file__),
        "pooled_adapter": runner.identity(pooled.__file__),
        "pooled_evidence": runner.identity(evidence.__file__),
        "native_runner": runner.identity(runner.__file__),
        "queries": runner.identity(queries.__file__),
        "file_relations": runner.identity(files.__file__),
        "psm_probability": runner.identity(entrapment.__file__),
        "mass_equivalent": runner.identity(mass_equivalent.__file__),
        "anchor_bag_matcher": runner.identity(anchor_bag_matcher.__file__),
        "peptides": runner.identity(peptides.__file__),
    }
    manifest = {
        "schema": "package_mapping_preparation/v1",
        "complete": True,
        "scientific_model": queries.MODEL,
        "acceptance": ACCEPTANCE,
        "policy": queries.POLICY,
        "files": graph_files,
        "input_preparation": runner.identity(inputs_path),
        "cohort_input_manifest": runner.identity(inputs_path),
        "references": template["references"],
        "auxiliary_taxonomy": template["auxiliary_taxonomy"],
        "catalogue_binding": {**template["catalogue_binding"], "canonical_reference_preparation": template_identity},
        "population": prepared_population,
        "query_counts": query_counts,
        "forms": forms,
        "producers": producers,
        "reference_identity_policy": "Frozen content hashes and unchanged metadata; cache reuse requires a fresh allocation-side content receipt.",
        "elapsed_seconds": time.perf_counter() - started,
    }
    runner.write_json(preparation_directory / "PREPARATION.json", manifest)
    logger.info(
        "Prepared {} accepted observations and {} normalized peptides",
        population["accepted_psms"],
        population["peptide_count"],
    )
    return manifest


def _prepared(run_root: Path, output: Path) -> dict:
    preparation = runner.read_json(output / "preparation/PREPARATION.json")
    if (
        preparation["complete"] is not True
        or preparation["scientific_model"] != queries.MODEL
        or preparation["policy"] != queries.POLICY
        or preparation["acceptance"] != ACCEPTANCE
    ):
        raise ValueError("Taxonomy query preparation is incomplete or uses different scientific definitions")
    inputs = runner.read_json(runner.check_identity(preparation["cohort_input_manifest"], digest=True))
    if inputs["prepared_searches"] != runner.identity(run_root / "PREPARED.json") or inputs[
        "native_results"
    ] != runner.identity(run_root / "reporting/pooled/COMPLETE.json"):
        raise ValueError("Taxonomy preparation no longer binds the current native search results")
    for key in ("pooled_cohort", "pooled_observations"):
        runner.check_identity(inputs[key], digest=True)
    return preparation


def _physical_state(path: Path) -> dict:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "inode": stat.st_ino,
    }


def _reference_content(preparation: dict, output: Path) -> dict:
    path = output / "REFERENCE_CONTENT.json"
    records = {**preparation["references"], **preparation["auxiliary_taxonomy"]}
    if path.exists():
        receipt = runner.read_json(path)
        if receipt["schema"] != "figure5_taxonomy_reference_content/v1" or receipt["complete"] is not True:
            raise ValueError("Reference content receipt is incomplete")
        if receipt["references"] != records:
            raise ValueError("Reference content receipt belongs to different frozen references")
        for name, record in records.items():
            if _physical_state(Path(record["path"])) != receipt["physical_state"][name]:
                raise ValueError(f"Frozen reference changed after content validation: {name}")
        return runner.identity(path)
    started = time.perf_counter()
    states = {}
    for name, record in records.items():
        source = Path(record["path"])
        states[name] = _physical_state(source)
        logger.info("Validating immutable reference content: {} ({} bytes)", name, record["size"])
        runner.check_identity(record, digest=True)
        if _physical_state(source) != states[name]:
            raise ValueError(f"Frozen reference changed during content validation: {name}")
    runner.write_json(
        path,
        {
            "schema": "figure5_taxonomy_reference_content/v1",
            "complete": True,
            "references": records,
            "physical_state": states,
            "elapsed_seconds": time.perf_counter() - started,
            "producer": runner.identity(__file__),
        },
    )
    return runner.identity(path)


def profile_queries(  # noqa: PLR0913 -- explicit cache and allocation controls
    run_root: Path,
    output: Path | None = None,
    *,
    previous_preparation: Path,
    previous_scan: Path,
    profile_output: Path | None = None,
    workers: int = 32,
    progress_seconds: float = 60,
) -> dict:
    """Profile full uncovered-query indices on whole representative reference partitions.

    Parameters
    ----------
    run_root, output : pathlib.Path
        Frozen relaunch root and optional taxonomy destination.
    previous_preparation, previous_scan : pathlib.Path
        Certified complete full-scan cache; exact matching queries are reused.
    profile_output : pathlib.Path, optional
        Fresh profile directory inside the run root. The existing taxonomy
        preparation remains the input, and all profile artifacts use this directory.
    workers : int
        Allocated CPU count used for index construction and partition workers.
    progress_seconds : float
        Logging heartbeat interval.

    Returns
    -------
    dict
        Technical profile explicitly excluding complete scientific coverage claims.
    """
    started = time.perf_counter()
    output = _root(run_root, output)
    directory = output / "profile" if profile_output is None else profile_output.resolve()
    if profile_output is not None and (
        directory == run_root.resolve() or not directory.is_relative_to(run_root.resolve())
    ):
        raise ValueError("Explicit taxonomy profile output must be below its prepared run root")
    current = _prepared(run_root, output)
    directory.mkdir(parents=True)
    configure_logging(directory / "profile.log")
    progress = queries._Progress(progress_seconds)
    previous, old_scan, history = incremental._history(previous_preparation, previous_scan, current)
    reference_content = _reference_content(current, output if profile_output is None else directory)
    work, _ = shared._work(output / "preparation", old_scan["partitions"], old_scan["chunk_residues"], progress_seconds)
    delta, route = incremental._route_queries(current, previous, directory, progress)
    execution = None
    topology = scanner._topology(workers)
    measured_shards = []
    resources = {"worker_cpu_ids": topology["worker_cpus"], "workers_requested": workers}
    timing = {}
    if route["uncovered_queries"]:
        work = {
            **work,
            **delta,
            "query_scope": "complete uncovered-query index; representative reference partitions only",
        }
        scan_output = directory / "scan"
        scan_output.mkdir()
        scanner._bind_plan(scan_output, work)
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        count = work["partition_counts"]["uniref100"]
        selected = {count // 2} | {index * count // min(workers, count) for index in range(min(workers, count))}
        pending = [("uniref100", partition) for partition in sorted(selected)] + [
            (name, work["partition_counts"][name] // 2) for name in scanner.REFERENCES if name != "uniref100"
        ]
        execution = shared._execute(
            scan_output,
            {
                **work,
                "work_sha256": digest,
                "output": str(scan_output),
                "progress_seconds": progress_seconds,
            },
            topology,
            pending,
        )
        result = runner.read_json(execution["result"]["path"])
        index = runner.read_json(execution["index"]["path"])
        for name, partition in pending:
            _path, marker = scanner._paths(scan_output, name, partition)
            measured_shards.append(runner.read_json(marker)["shard"])
        resources.update(
            {
                "index_bytes": index["index_bytes"],
                "index_owner_peak_rss_kib": index["peak_rss_kib"],
                "max_worker_peak_rss_kib": max(worker["peak_rss_kib"] for worker in result["workers"].values()),
                "worker_pss_sum_kib": sum(worker["memory"]["pss_kib"] for worker in result["workers"].values()),
                "max_worker_private_kib": max(worker["memory"]["private_kib"] for worker in result["workers"].values()),
                "index_owner_memory": result["index_owner_memory"],
                "workers_observed": len(result["workers"]),
                "memory_scope": result["memory_scope"],
            }
        )
        timing.update(index_build_seconds=index["build_seconds"], worker_execution_seconds=result["elapsed_seconds"])
    partition_metrics = {
        name: {
            "total_partitions": count,
            "measured_partitions": sum(shard["reference"] == name for shard in measured_shards),
            "reference_bytes": work["references"][name]["size"],
            **{
                f"measured_{field}": sum(shard[field] for shard in measured_shards if shard["reference"] == name)
                for field in ("bytes", "records", "residues", "chunks", "cpu_seconds", "elapsed_seconds")
            },
        }
        for name, count in work["partition_counts"].items()
    }
    resources["coordinator_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing["elapsed_seconds"] = time.perf_counter() - started
    record = {
        "schema": "figure5_taxonomy_profile/v1",
        "status": "profile_complete",
        "scientific_complete": False,
        "preparation": runner.identity(output / "preparation/PREPARATION.json"),
        "history": history,
        "reference_content": reference_content,
        "coverage": route,
        "delta": delta,
        "execution": execution,
        "resources": resources,
        "timing": timing,
        "partitions": partition_metrics,
        "scope": "Whole byte partitions spread across UniRef plus middle partitions of the other frozen references, with every uncovered query; no no-hit certificate.",
        "producer": runner.identity(__file__),
    }
    runner.write_json(directory / "PROFILE.json", record)
    return record


def map_queries(  # noqa: PLR0913 -- explicit cache and allocation controls
    run_root: Path,
    output: Path | None = None,
    *,
    previous_preparation: Path,
    previous_scan: Path,
    workers: int = 32,
    progress_seconds: float = 60,
) -> dict:
    """Reuse certified exact queries and fully scan every uncovered query.

    Parameters
    ----------
    run_root, output : pathlib.Path
        Frozen relaunch root and optional taxonomy destination.
    previous_preparation, previous_scan : pathlib.Path
        Complete historical cache with identical reference bytes and matchers.
    workers : int
        Allocated pinned worker CPUs.
    progress_seconds : float
        Logging heartbeat interval.

    Returns
    -------
    dict
        Complete all-reference scan with certified disjoint cached/delta coverage.
    """
    output = _root(run_root, output)
    current = _prepared(run_root, output)
    _reference_content(current, output)
    incremental.run(
        output / "preparation", previous_preparation, previous_scan, output / "scan", workers, progress_seconds
    )
    return runner.read_json(output / "scan/SCAN.json")


def _food_identity(record: dict) -> dict:
    path = Path(record["path"])
    actual = runner.identity(path)
    if actual["sha256"] != record["sha256"] or actual["size"] != record["bytes"]:
        raise ValueError(f"Frozen food catalogue input changed: {path}")
    return actual


def _food_counts(data: Path, food_catalogue: Path) -> dict:
    catalogue = runner.read_json(food_catalogue)
    if catalogue["schema"] != "figure5_food_catalogue/v1":
        raise ValueError("Food association requires the frozen reviewed Figure 5 catalogue")
    selection_identity = _food_identity(catalogue["inputs"]["reviewed_selection"])
    ontology_identities = [_food_identity(source["identity"]) for source in catalogue["sources"]]
    selection = pd.read_csv(selection_identity["path"])
    frozen_identity = _food_identity(catalogue["outputs"]["food_catalogue.csv"])
    frozen = pd.read_csv(frozen_identity["path"])
    keys = ["species_taxid", "food_name", "food_group", "evidence_term"]
    if (
        selection[keys]
        .sort_values("species_taxid")
        .reset_index(drop=True)
        .equals(frozen[keys].sort_values("species_taxid").reset_index(drop=True))
        is False
    ):
        raise ValueError("Frozen food catalogue differs from its reviewed selection")
    species = pd.read_csv(data / "fig5_species_contributions.csv")
    if species["species_taxid"].duplicated().any() or frozen["species_taxid"].duplicated().any():
        raise ValueError("Food counts require one species row per exact reviewed taxid")
    counts = frozen[["food_group", "food_name", "species_taxid", "species"]].merge(
        species[["species_taxid", "species", "catalogue_peptides", "appended_peptides", "total_peptides"]],
        on="species_taxid",
        how="left",
        validate="1:1",
        suffixes=("", "_current"),
    )
    observed = counts["species_current"].notna()
    if not counts.loc[observed, "species"].equals(counts.loc[observed, "species_current"]):
        raise ValueError("Current taxonomy name differs from the frozen food catalogue")
    for name in ("catalogue_peptides", "appended_peptides", "total_peptides"):
        counts[name] = counts[name].fillna(0).astype("int64")
    if not counts["total_peptides"].eq(counts["catalogue_peptides"] + counts["appended_peptides"]).all():
        raise ValueError("Food peptide counts violate disjoint any-AN precedence")
    counts[list(FOOD_COLUMNS)].to_csv(data / "food_counts.csv", index=False)
    shutil.copyfile(frozen_identity["path"], data / "food_catalogue.csv")
    return {
        "catalogue": runner.identity(food_catalogue),
        "reviewed_selection": selection_identity,
        "food_catalogue": frozen_identity,
        "ontology": ontology_identities,
        "semantics": "Exact frozen reviewed species selection; fresh species-resolved normalized peptide counts with any appended-primary precedence.",
    }


def reduce(  # noqa: PLR0913 -- explicit analysis and spill resource controls
    run_root: Path,
    output: Path | None = None,
    *,
    scratch_root: Path,
    threads: int = 32,
    memory_gb: int = 192,
    progress_seconds: float = 60,
    food_catalogue: Path = DEFAULT_FOOD_CATALOGUE,
) -> dict:
    """Reduce all hits to fresh LCA and publish renderer-compatible taxonomy data.

    Parameters
    ----------
    run_root, output : pathlib.Path
        Frozen relaunch root and optional taxonomy destination.
    scratch_root : pathlib.Path
        Allocated temporary storage for bounded reduction scratch data.
    threads, memory_gb : int
        Reduction CPU count and bounded external-sort memory; taxonomy needs extra RAM.
    progress_seconds : float
        Logging heartbeat interval.
    food_catalogue : pathlib.Path
        Frozen finite reviewed FoodOn catalogue provenance manifest.

    Returns
    -------
    dict
        Completed scientific outputs binding fresh reporting, full scan and taxonomy.
    """
    output = _root(run_root, output)
    current = _prepared(run_root, output)
    _reference_content(current, output)
    configure_logging(output / "reduce.log")
    reducer.reduce(
        output / "preparation",
        output / "scan",
        output / "reduction",
        scratch_root=scratch_root,
        threads=threads,
        memory_gb=memory_gb,
        progress_seconds=progress_seconds,
    )
    data = output / "data"
    figure_data.build_figure_data(output / "preparation", output / "reduction", data)
    local = pd.read_parquet(data / "peptides_by_run.parquet", columns=["sample", "norm", "catalogue", "appended"])
    local.to_parquet(data / "fig5_identifications_by_run.parquet", index=False)
    food = _food_counts(data, food_catalogue)
    _prepared(run_root, output)
    _reference_content(current, output)
    record = {
        "schema": "figure5_intact_taxonomy/v1",
        "status": "complete",
        "scientific_model": queries.MODEL,
        "acceptance": ACCEPTANCE,
        "policy": queries.POLICY,
        "complete": True,
        "execution_complete": True,
        "inputs": {
            "prepared": runner.identity(run_root / "PREPARED.json"),
            "native_results": runner.identity(run_root / "reporting/pooled/COMPLETE.json"),
            "preparation": runner.identity(output / "preparation/PREPARATION.json"),
            "scan": runner.identity(output / "scan/SCAN.json"),
            "reference_content": runner.identity(output / "REFERENCE_CONTENT.json"),
            "reduction": runner.identity(output / "reduction/REDUCTION.json"),
            "data": runner.identity(data / "DATA.json"),
            "food": food,
        },
        "outputs": {label: runner.identity(data / name) for label, name in OUTPUTS.items()},
        "producer": runner.identity(__file__),
    }
    runner.write_json(output / "COMPLETE.json", record)
    return record


@app.command("prepare")
def prepare_command(  # noqa: PLR0913 -- explicit CLI inputs and allocation controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    reference_preparation: Path = typer.Option(DEFAULT_REFERENCE_PREPARATION, exists=True),
    workers: int = 48,
    batch_size: int = 256,
    progress_seconds: float = 60,
) -> None:
    """Prepare fresh accepted-spectrum queries inside a Slurm allocation."""
    prepare(
        run_root,
        output,
        reference_preparation=reference_preparation,
        workers=workers,
        batch_size=batch_size,
        progress_seconds=progress_seconds,
    )


@app.command("profile")
def profile_command(  # noqa: PLR0913 -- explicit CLI inputs and allocation controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    profile_output: Path | None = None,
    previous_preparation: Path = typer.Option(..., exists=True),
    previous_scan: Path = typer.Option(..., exists=True),
    workers: int = 32,
    progress_seconds: float = 60,
) -> None:
    """Measure a whole representative partition before a complete delta scan."""
    profile_queries(
        run_root,
        output,
        previous_preparation=previous_preparation,
        previous_scan=previous_scan,
        profile_output=profile_output,
        workers=workers,
        progress_seconds=progress_seconds,
    )


@app.command("map")
def map_command(  # noqa: PLR0913 -- explicit CLI inputs and allocation controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    previous_preparation: Path = typer.Option(..., exists=True),
    previous_scan: Path = typer.Option(..., exists=True),
    workers: int = 32,
    progress_seconds: float = 60,
) -> None:
    """Scan every new query across all reference records without a hit cap."""
    map_queries(
        run_root,
        output,
        previous_preparation=previous_preparation,
        previous_scan=previous_scan,
        workers=workers,
        progress_seconds=progress_seconds,
    )


@app.command("reduce")
def reduce_command(  # noqa: PLR0913 -- explicit CLI inputs and allocation controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    scratch_root: Path = typer.Option(...),
    threads: int = 32,
    memory_gb: int = 192,
    progress_seconds: float = 60,
    food_catalogue: Path = typer.Option(DEFAULT_FOOD_CATALOGUE, exists=True),
) -> None:
    """Publish fresh complete LCA, source contributions and frozen-catalogue food counts."""
    reduce(
        run_root,
        output,
        scratch_root=scratch_root,
        threads=threads,
        memory_gb=memory_gb,
        progress_seconds=progress_seconds,
        food_catalogue=food_catalogue,
    )


if __name__ == "__main__":
    app()
