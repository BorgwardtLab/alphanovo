"""Prepare package-mapping queries from the completed pooled MSFragger searches."""

import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils import anchor_bag_matcher, entrapment, mass_equivalent, peptides
from alphanovo.utils.entrapment import ACCEPT_PROBABILITY, passes_percolator_probability
from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from outputs import anchor_mapping_evidence as evidence
from outputs import anchor_mapping_runner as runner
from outputs.anchor_mapping_inputs import ACCEPTANCE

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
DEFAULT_LAUNCH_ROOT = OUTPUT_ROOT / "dda_three_searches_20260923T193218Z"
DEFAULT_BASELINE_ROOT = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/pooled_fasta_overlap_20260923T101830Z_31e9612dd"
)
DEFAULT_REFERENCE_PREPARATION = OUTPUT_ROOT / "package_mapping/preparation"
DEFAULT_OUTPUT = OUTPUT_ROOT / "package_mapping_pooled_20260924T074608Z"
ASSIGNMENT_COLUMNS = (
    "arm",
    "search_arm",
    "basis_spectra",
    "appended_spectra",
    "accepted_spectra",
    "basis_sequences",
    "appended_sequences",
    "distinct_normalized_sequences",
)
RUN_ASSIGNMENT_COLUMNS = (
    "sample",
    "search_arm",
    "arm",
    *ASSIGNMENT_COLUMNS[2:],
    "decoy_rows_excluded",
    "spectrum_identifier",
    "spectrum_counting_unit",
)
MEMBERSHIP_SCHEMA = pa.schema(
    [("sample", pa.string()), ("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]
)
QUERY_SCHEMA = pa.schema(list(MEMBERSHIP_SCHEMA)[1:])


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _identity_content(record: dict) -> tuple[str, int]:
    if not {"sha256", "size"} <= record.keys():
        raise ValueError("Frozen identity lacks SHA256 or size")
    return record["sha256"], record["size"]


def _check_record(record: dict, *, digest: bool = False) -> Path:
    return runner.check_identity(record, digest=digest)


def _matches_path(record: dict, path: Path) -> bool:
    current = runner.identity(path)
    return Path(record["path"]).resolve() == path.resolve() and _identity_content(record) == _identity_content(current)


def _completion_output(completion: dict, name: str) -> dict:
    matches = [record for record in completion["outputs"] if Path(record["path"]).name == name]
    if len(matches) != 1:
        raise ValueError(f"Completion must bind exactly one {name}")
    return matches[0]


def _physical_cpus(workers: int) -> list[int]:
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Pooled preparation performs large input reads and must run inside a Slurm allocation")
    allocated = sorted(os.sched_getaffinity(0))
    physical = {}
    for cpu in allocated:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = ((topology / "physical_package_id").read_text(), (topology / "core_id").read_text())
        physical.setdefault(key, cpu)
    if len(physical) < workers:
        raise ValueError(f"Requested {workers} per-run workers but only {len(physical)} physical CPUs are allocated")
    return sorted(physical.values())[:workers]


def _source_from_protein(protein: str) -> str | None:
    if not protein:
        raise ValueError("Accepted search row has no primary Protein")
    if protein.startswith("rev_"):
        return None
    return "appended" if protein.startswith("a|alphanovo") else "catalogue"


def _new_counts() -> dict[str, dict]:
    return {source: {"accepted": 0, "members": set()} for source in ("catalogue", "appended")}


def _assignment(arm: str, search_arm: str, counts: dict[str, dict]) -> dict:
    catalogue = counts["catalogue"]
    appended = counts["appended"]
    catalogue_members = catalogue["members"]
    appended_members = appended["members"]
    return {
        "arm": arm,
        "search_arm": search_arm,
        "basis_spectra": catalogue["accepted"],
        "appended_spectra": appended["accepted"],
        "accepted_spectra": catalogue["accepted"] + appended["accepted"],
        "basis_sequences": len(catalogue_members - appended_members),
        "appended_sequences": len(appended_members),
        "distinct_normalized_sequences": len(catalogue_members | appended_members),
    }


def _stream_search(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- one-pass census and split-file validation
    psm_record: dict,
    runs: list[str],
    *,
    arm: str,
    search_arm: str,
    split_directory: Path | None,
    progress_seconds: float,
) -> tuple[dict, list[dict], dict, int]:
    """Read one pooled accepted-PSM table exactly once and measure its population."""
    csv.field_size_limit(sys.maxsize)
    run_set = set(runs)
    if len(run_set) != len(runs):
        raise ValueError("The pooled cohort repeats an acquisition")
    raw_counts = dict.fromkeys(("psms", "background", "prediction", "decoy"), 0)
    per_run = {run: _new_counts() for run in runs}
    run_decoys = dict.fromkeys(runs, 0)
    cohort = _new_counts()
    seen = set()
    decoys = 0
    handles = {}
    writers = {}
    digest = hashlib.sha256()
    required = evidence.PSM_COLUMNS | {"Mapped Proteins", "Probability"}
    if split_directory is not None:
        split_directory.mkdir(parents=True)
    with TemporaryDirectory(prefix="pooled-psm-splits-") as temporary:
        try:
            with Path(psm_record["path"]).open("rb") as binary:

                def lines() -> Iterator[str]:
                    for line in binary:
                        digest.update(line)
                        yield line.decode("utf-8")

                reader = csv.DictReader(lines(), delimiter="\t")
                missing = required - set(reader.fieldnames or ())
                if missing:
                    raise ValueError(f"Pooled PSM table lacks required columns: {sorted(missing)}")
                if split_directory is not None:
                    for run in runs:
                        handle = (Path(temporary) / f"{run}.tsv").open("x", encoding="utf-8", newline="")
                        handles[run] = handle
                        writer = csv.DictWriter(
                            handle, fieldnames=reader.fieldnames, delimiter="\t", lineterminator="\n"
                        )
                        writer.writeheader()
                        writers[run] = writer
                last_progress = time.monotonic()
                rows = 0
                for line_number, row in enumerate(reader, 2):
                    rows += 1
                    raw_counts["psms"] += 1
                    spectrum = row["Spectrum"]
                    parts = spectrum.rsplit(".", 3)
                    if len(parts) != 4 or parts[0] not in run_set:
                        raise ValueError(f"{psm_record['path']}:{line_number}: spectrum is outside the frozen cohort")
                    run, first, second, charge = parts
                    if (
                        not first.isdigit()
                        or first != second
                        or not charge.isdigit()
                        or int(first) <= 0
                        or int(charge) <= 0
                        or int(charge) != int(row["Charge"])
                    ):
                        raise ValueError(f"{psm_record['path']}:{line_number}: malformed Spectrum {spectrum!r}")
                    source = _source_from_protein(row["Protein"])
                    if source is None:
                        decoys += 1
                        raw_counts["decoy"] += 1
                        run_decoys[run] += 1
                        continue
                    raw_counts["background" if source == "catalogue" else "prediction"] += 1
                    if not passes_percolator_probability(row["Probability"]):
                        continue
                    if spectrum in seen:
                        raise ValueError(
                            f"{psm_record['path']}:{line_number}: duplicate accepted Spectrum {spectrum!r}"
                        )
                    seen.add(spectrum)
                    sequence = row["Peptide"]
                    if (
                        not 7 <= len(sequence) <= 50
                        or len(sequence) != int(row["Peptide Length"])
                        or set(sequence) - evidence.AA_UNITS.keys()
                    ):
                        raise ValueError(f"{psm_record['path']}:{line_number}: invalid accepted Peptide")
                    norm = peptides.normalize_peptide_sequence(sequence)
                    run_counts = per_run[run][source]
                    run_counts["accepted"] += 1
                    run_counts["members"].add(norm)
                    cohort[source]["accepted"] += 1
                    cohort[source]["members"].add(norm)
                    if split_directory is not None:
                        writers[run].writerow(row)
                    now = time.monotonic()
                    if now - last_progress >= progress_seconds:
                        logger.info("Streaming {}: {:,} rows; {:,} retained PSMs", arm, rows, len(seen))
                        last_progress = now
        finally:
            for handle in handles.values():
                handle.close()
        if digest.hexdigest() != psm_record["sha256"]:
            raise ValueError(f"Pooled PSM SHA256 differs from completion: {psm_record['path']}")
        if split_directory is not None:
            for run in runs:
                files._publish(Path(temporary) / f"{run}.tsv", split_directory / f"{run}.tsv", exclusive=True)
    rows = []
    for run in runs:
        item = _assignment(
            arm,
            search_arm,
            {source: per_run[run][source] for source in ("catalogue", "appended")},
        )
        item.update(
            sample=run,
            decoy_rows_excluded=run_decoys[run],
            spectrum_identifier="Spectrum",
            spectrum_counting_unit="stable Spectrum",
        )
        rows.append(item)
    logger.info("Completed {} census: {} ({} decoy rows excluded)", arm, _assignment(arm, search_arm, cohort), decoys)
    assignment = _assignment(arm, search_arm, cohort)
    assignment["raw_report_counts"] = raw_counts
    return assignment, rows, per_run, decoys


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with TemporaryDirectory(prefix="pooled-assignments-") as temporary:
        staged = Path(temporary) / "assignments.csv"
        with staged.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        files._publish(staged, path, exclusive=True)


def _write_memberships(output: Path, runs: list[str], per_run: dict, cohort: dict) -> tuple[dict, dict]:
    evidence_path = output / "evidence_by_run.parquet"
    query_path = output / "queries.parquet"

    def evidence_rows() -> Iterator[dict]:
        for run in runs:
            members = per_run[run]
            for norm in sorted(members["catalogue"]["members"] | members["appended"]["members"]):
                yield {
                    "sample": run,
                    "norm": norm,
                    "catalogue": norm in members["catalogue"]["members"],
                    "appended": norm in members["appended"]["members"],
                }

    files.write_rows(evidence_path, MEMBERSHIP_SCHEMA, evidence_rows())
    files.write_rows(
        query_path,
        QUERY_SCHEMA,
        (
            {
                "norm": norm,
                "catalogue": norm in cohort["catalogue"]["members"],
                "appended": norm in cohort["appended"]["members"],
            }
            for norm in sorted(cohort["catalogue"]["members"] | cohort["appended"]["members"])
        ),
    )
    return runner.identity(evidence_path), runner.identity(query_path)


def _validate_execution_workflow(completion: dict, workflow_path: Path) -> None:
    """Bind the historical invocation to either its original or verified relocated workflow."""
    command = completion["command"]
    if command.count("--workflow") != 1:
        raise ValueError("Completed pooled AN+ command must name one workflow")
    executed_path = command[command.index("--workflow") + 1]
    if "storage_relocation" in completion:
        relocation = completion["storage_relocation"]
        original = _read_json(_check_record(relocation["original_manifest"], digest=True))
        if original["command"] != command:
            raise ValueError("Relocated completion changed the historical execution command")
        if not _matches_path(relocation["execution_paths"][executed_path], workflow_path):
            raise ValueError("Relocated execution workflow does not match its preserved binding")
    elif Path(executed_path).resolve() != workflow_path.resolve():
        raise ValueError("Completed pooled AN+ command does not use its bound workflow")


def _validated_settings(launch_root: Path, plus_completion: dict, baseline: dict) -> tuple[dict, dict]:
    configuration = _read_json(launch_root / "msfragger_an.json")
    start = _read_json(launch_root / "msfragger_an/START.json")
    if (
        not _matches_path(start["configuration"], launch_root / "msfragger_an.json")
        or start.get("engine") != "msfragger"
    ):
        raise ValueError("Executed pooled AN+ search does not bind msfragger_an.json")
    equivalence = _read_json(launch_root / "msfragger_an/WORKFLOW_EQUIVALENCE.json")
    workflow_path = launch_root / "msfragger_an/search.workflow"
    if (
        not _matches_path(equivalence.get("search", {}), workflow_path)
        or not _matches_path(equivalence.get("original", {}), Path(configuration["workflow"]))
        or equivalence.get("changed_keys") != ["database.db-path"]
    ):
        raise ValueError("Executed pooled AN+ workflow differs beyond its database path")
    _validate_execution_workflow(plus_completion, workflow_path)
    params_record = _completion_output(plus_completion, "fragger.params")
    params_path = _check_record(params_record, digest=True)
    if params_path.resolve() != (launch_root / "msfragger_an/fragger.params").resolve():
        raise ValueError("Completed AN+ parameters are outside the completed search")
    actual = evidence.read_settings(params_path)
    original_path = Path(configuration["original_parameters"])
    original_record = [
        record for record in configuration["tools"] if Path(record["path"]).resolve() == original_path.resolve()
    ]
    if len(original_record) != 1:
        raise ValueError("AN+ launch specification does not freeze its original MSFragger parameters")
    _check_record(original_record[0], digest=True)
    expected = evidence.read_settings(original_path)
    expected.update(database_name=actual["database_name"], num_threads=actual["num_threads"])
    if actual != expected:
        raise ValueError("Completed pooled AN+ parameters differ beyond database and thread count")
    baseline_params = evidence.read_settings(_check_record(baseline["workflow"]).parent / "fragger.params")
    common = {key: value for key, value in actual.items() if key not in ("database_name", "num_threads")}
    baseline_common = {
        key: value for key, value in baseline_params.items() if key not in ("database_name", "num_threads")
    }
    if common != baseline_common:
        differing = sorted(
            key for key in common.keys() | baseline_common.keys() if common.get(key) != baseline_common.get(key)
        )
        raise ValueError(f"AN-/AN+ effective search settings differ: {differing}")
    for key, expected_value in evidence.EXPECTED_PARAMS.items():
        if actual.get(key) != expected_value:
            raise ValueError(f"Unsupported pooled search profile: {key}={actual.get(key)!r}")
    profile = evidence.make_profile(common)
    bindings = {
        "anplus_workflow": runner.identity(workflow_path),
        "anplus_fragger_params": params_record,
        "baseline_workflow": baseline["workflow"],
        "baseline_fragger_params": runner.identity(Path(baseline["workflow"]["path"]).parent / "fragger.params"),
        "effective_settings": common,
    }
    return profile, bindings


def _worker_init(counter: Synchronized, cpus: list[int]) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if index >= len(cpus):
        raise ValueError("More annotation workers started than pinned physical CPUs")
    os.sched_setaffinity(0, {cpus[index]})
    evidence.numba.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _accepted_rows(  # noqa: C901 -- validate independent accepted-spectrum fields
    path: Path, run: str, counts: dict, members: dict, expected_sha256: str
) -> Iterator[dict]:
    """Translate a split pooled PSM stream into the legacy annotation row contract."""
    csv.field_size_limit(sys.maxsize)
    digest = hashlib.sha256()
    seen = set()
    with path.open("rb") as binary:

        def lines() -> Iterator[str]:
            for line in binary:
                digest.update(line)
                yield line.decode("utf-8")

        reader = csv.DictReader(lines(), delimiter="\t")
        missing = (evidence.PSM_COLUMNS | {"Probability"}) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing annotation columns {sorted(missing)}")
        for line_number, row in enumerate(reader, 2):
            source = _source_from_protein(row["Protein"])
            if source is None:
                raise ValueError(f"{path}:{line_number}: split accepted PSM contains a decoy")
            if not passes_percolator_probability(row["Probability"]):
                raise ValueError(f"{path}:{line_number}: split PSM fails the probability threshold")
            spectrum = row["Spectrum"]
            parts = spectrum.rsplit(".", 3)
            if len(parts) != 4 or parts[0] != run:
                raise ValueError(f"{path}:{line_number}: Spectrum does not identify run {run}")
            scan, scan_again, charge = map(int, parts[1:])
            if scan <= 0 or scan != scan_again or charge != int(row["Charge"]) or charge <= 0:
                raise ValueError(f"{path}:{line_number}: scan/charge identity mismatch")
            if spectrum in seen:
                raise ValueError(f"{path}:{line_number}: duplicate accepted Spectrum")
            seen.add(spectrum)
            sequence = row["Peptide"]
            if not 7 <= len(sequence) <= 50 or len(sequence) != int(row["Peptide Length"]):
                raise ValueError(f"{path}:{line_number}: invalid peptide length")
            if set(sequence) - evidence.AA_UNITS.keys():
                raise ValueError(f"{path}:{line_number}: unsupported peptide residue")
            norm = peptides.normalize_peptide_sequence(sequence)
            counts[source]["accepted"] += 1
            members[source].add(norm)
            observed_mass = float(row["Calibrated Observed Mass"])
            calculated_mass = float(row["Calculated Peptide Mass"])
            precursor_mz = float(row["Observed M/Z"])
            retention = float(row["Retention"]) / 60
            values = {
                "observed_neutral_mass": observed_mass,
                "calculated_neutral_mass": calculated_mass,
                "precursor_mz": precursor_mz,
                "rt": retention,
            }
            if (
                any(not math.isfinite(value) or value <= 0 for value in (observed_mass, calculated_mass, precursor_mz))
                or not math.isfinite(retention)
                or retention < 0
            ):
                raise ValueError(f"{path}:{line_number}: nonphysical mass, m/z, or retention value")
            yield {
                "sample": run,
                "source": source,
                "search_arm": "uhgp90",
                "spectrum": spectrum,
                "native_scan": scan,
                "charge": charge,
                "sequence": sequence,
                "norm": norm,
                "_tmp_mods": row["Assigned Modifications"],
                **values,
                "protein_start": row["Protein Start"],
            }
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Split pooled PSM SHA256 changed: {path}")


def _annotate_run(job: dict) -> dict:  # noqa: C901, PLR0915 -- bounded annotation and complete population validation
    run = job["sample"]
    started = time.perf_counter()
    output_path = Path(job["evidence_dir"]) / f"{run}.parquet"
    sidecar_path = Path(job["evidence_dir"]) / f"{run}.json"
    with TemporaryDirectory(prefix="pooled-evidence-stage-") as temporary:
        partial = Path(temporary) / f"{run}.parquet"
        if output_path.exists() or sidecar_path.exists():
            raise FileExistsError(f"Refusing to replace pooled evidence for {run}")
        evidence.validate_annotation_sources(job)
        psm = job["psm"]
        mzml = job["mzml"]
        _check_record(psm)
        _check_record(mzml)
        counts = {source: {"accepted": 0, "emitted": 0} for source in ("catalogue", "appended")}
        members = {source: set() for source in counts}
        translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
        batch = []
        emitted = 0
        last_progress = time.monotonic()
        coverage = Counter()
        with evidence.StrictIndexedMzML(mzml["path"], use_index=True, read_schema=False, iterative=True) as reader:
            scans = evidence.native_index(reader)
            with pq.ParquetWriter(partial, evidence.SCHEMA, compression="zstd") as writer:

                def flush() -> None:
                    nonlocal emitted, last_progress
                    if not batch:
                        return
                    translated = list(evidence.translate_batch(batch, translator))
                    records, reads, peaks = evidence.annotate_batch(
                        translated, reader, scans, job["profile"]["fragment_types"]
                    )
                    writer.write_table(pa.Table.from_pylist(records, schema=evidence.SCHEMA))
                    emitted += len(records)
                    coverage["spectrum_reads"] += reads
                    coverage["peak_reads"] += peaks
                    for record in records:
                        counts[record["source"]]["emitted"] += 1
                    batch.clear()
                    now = time.monotonic()
                    if now - last_progress >= job["progress_seconds"]:
                        logger.info(
                            "{}: annotated {:,} accepted PSMs on CPU {}", run, emitted, sorted(os.sched_getaffinity(0))
                        )
                        last_progress = now

                for row in _accepted_rows(Path(psm["path"]), run, counts, members, psm["sha256"]):
                    batch.append(row)
                    if len(batch) >= job["batch_size"]:
                        flush()
                flush()
        for source, source_counts in counts.items():
            expected = job["memberships"][source]
            if source_counts["accepted"] != expected["accepted"] or members[source] != set(expected["members"]):
                raise ValueError(f"Annotated pooled membership differs from the streamed census: {run}/{source}")
            if source_counts["emitted"] != source_counts["accepted"]:
                raise ValueError(f"Annotation lost accepted observations: {run}/{source}")
            source_counts.update(
                unique_normalized_peptides=len(members[source]),
                normalized_membership_sha256=evidence.membership_hash(members[source]),
            )
        _check_record(psm)
        _check_record(mzml)
        evidence.validate_annotation_sources(job)
        files._publish(partial, output_path, exclusive=True)
        payload = {
            "schema": "anchor_mapping_evidence/v2",
            "scientific_model": "spectrum_constrained_mass_intervals/v1",
            "population": job["population"],
            "acceptance": ACCEPTANCE,
            "psm_probability": job["dependencies"]["psm_probability_filter"],
            "sample": run,
            "complete": True,
            "sampled": False,
            "profile": job["profile"],
            "counts": counts,
            "coverage": dict(coverage),
            "source_identities": job["source_identities"],
            "producer": job["producer"],
            "dependencies": job["dependencies"],
            "worker_cpus": sorted(os.sched_getaffinity(0)),
            "timing": {"elapsed_seconds": time.perf_counter() - started},
            "output": runner.identity(output_path),
        }
        try:
            evidence.validate_annotation_sources(job)
            runner.write_json(sidecar_path, payload)
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
        logger.info("Completed pooled evidence {}: {:,} PSMs", run, emitted)
        return {
            "sample": run,
            "sidecar": runner.identity(sidecar_path),
            "evidence": payload["output"],
            "worker_cpus": payload["worker_cpus"],
        }


def _annotate_all(  # noqa: PLR0913 -- explicit evidence, chemistry and CPU allocation
    output: Path,
    runs: list[str],
    per_run: dict,
    population: dict,
    psm_directory: Path,
    mzml: dict[str, dict],
    profile: dict,
    search_bindings: dict,
    workers: int,
    cpus: list[int],
    batch_size: int,
    progress_seconds: float,
) -> list[dict]:
    evidence_dir = output / "evidence"
    evidence_dir.mkdir()
    producer = runner.identity(__file__)
    dependencies: dict[str, object] = {
        name: importlib.metadata.version(name)
        for name in ("alphabase", "pyteomics", "numpy", "pandas", "pyarrow", "numba")
    }
    direct_url = importlib.metadata.distribution("alphabase").read_text("direct_url.json")
    dependencies["alphabase_direct_url"] = json.loads(direct_url) if direct_url else None
    dependencies["scientific_source_identities"] = {
        name: runner.identity(sys.modules[name].__file__)
        for name in (
            "alphanovo.utils.anchor_bag",
            "alphanovo.utils.mass_equivalent",
            "alphanovo.utils.peptides",
            "alphanovo.utils.entrapment",
            "outputs.anchor_mapping_evidence",
            "alphabase.spectral_library.annotate",
            "alphabase.peptide.fragment",
            "alphabase.psm_reader.msfragger_reader",
            "alphabase.constants.atom",
            "alphabase.constants.aa",
            "alphabase.constants.modification",
            "pyteomics.mzml",
        )
    }
    dependencies["fragment_configuration"] = runner.identity(evidence.FRAGMENT_CONFIGURATION)
    dependencies["psm_probability_filter"] = runner.identity(entrapment.__file__)
    jobs = []
    for run in runs:
        psm = runner.identity(psm_directory / f"{run}.tsv")
        identities = {
            "arm": "uhgp90",
            "psm": psm,
            "mzml": mzml[run],
            "workflow": search_bindings["anplus_workflow"],
            "fragger_params": search_bindings["anplus_fragger_params"],
            "completion": search_bindings["anplus_completion"],
            "configuration": search_bindings["anplus_configuration"],
        }
        jobs.append(
            {
                "sample": run,
                "evidence_dir": str(evidence_dir),
                "psm": psm,
                "mzml": mzml[run],
                "memberships": {
                    source: {
                        "accepted": per_run[run][source]["accepted"],
                        "members": sorted(per_run[run][source]["members"]),
                    }
                    for source in ("catalogue", "appended")
                },
                "population": population,
                "profile": profile,
                "source_identities": {"catalogue": identities, "appended": identities},
                "producer": producer,
                "dependencies": dependencies,
                "batch_size": batch_size,
                "progress_seconds": progress_seconds,
            }
        )
    context = multiprocessing.get_context("spawn")
    counter = context.Value("i", 0)
    results = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
        initargs=(counter, cpus),
    ) as pool:
        futures = {pool.submit(_annotate_run, job): job["sample"] for job in jobs}
        try:
            for future in as_completed(futures):
                results.append(future.result())
                logger.info("Completed {}/{} per-run annotation workers", len(results), len(jobs))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    if {item["sample"] for item in results} != set(runs):
        raise ValueError("Annotation workers did not cover the complete cohort")
    worker_cpus = [tuple(item["worker_cpus"]) for item in results]
    if any(len(cpu) != 1 or cpu[0] not in cpus for cpu in worker_cpus):
        raise ValueError("Annotation workers were not pinned to allocated physical CPUs")
    return sorted(results, key=lambda item: item["sample"])


def _build_graph(
    preparation: Path,
    results: list[dict],
    profile: dict,
    population: dict,
    progress_seconds: float,
) -> tuple[dict, dict, int, dict]:
    alphabet = Alphabet()
    with queries.GraphBuilder(preparation) as graph:
        for result in results:
            run = result["sample"]
            path = _check_record(result["evidence"], digest=True)
            file_id = graph.add_file(result["evidence"])
            with pq.ParquetFile(path) as parquet:
                offset = 0
                for batch in parquet.iter_batches(batch_size=queries.BATCH_SIZE, columns=list(runner.EVIDENCE_FIELDS)):
                    rows = batch.to_pylist()
                    for row in rows:
                        runner.validate_evidence_row(row, run, profile)
                    graph.ingest(file_id, [(offset + index, row) for index, row in enumerate(rows)], alphabet)
                    offset += len(rows)
                if offset != parquet.metadata.num_rows:
                    raise ValueError(f"Evidence parquet was not completely consumed: {run}")
        result = graph.finish(queries._Progress(progress_seconds))
    measured = result["population"]
    if measured["owners"] != population["accepted_psms"] or measured["norms"] != population["peptide_count"]:
        raise ValueError("Prepared owner population differs from the dynamically measured pooled census")
    expected_sources = {"catalogue": population["catalogue_psms"], "appended": population["appended_psms"]}
    if {source: values["owners"] for source, values in measured["sources"].items()} != expected_sources:
        raise ValueError("Prepared source owner counts differ from the pooled census")
    return result["files"], measured, result["forms"], result["query_counts"]


def _run_memberships(per_run: dict) -> dict:
    return {
        run: {
            source: {
                "accepted": values["accepted"],
                "unique_normalized_peptides": len(values["members"]),
                "normalized_membership_sha256": evidence.membership_hash(values["members"]),
            }
            for source, values in sources.items()
        }
        for run, sources in per_run.items()
    }


@app.command()
def prepare(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- sequential provenance-bound preparation stages
    launch_root: Path = typer.Option(DEFAULT_LAUNCH_ROOT, exists=True, file_okay=False),
    baseline_root: Path = typer.Option(DEFAULT_BASELINE_ROOT, exists=True, file_okay=False),
    reference_preparation: Path = typer.Option(DEFAULT_REFERENCE_PREPARATION, exists=True),
    output: Path = typer.Option(DEFAULT_OUTPUT),
    workers: int = typer.Option(48, min=1),
    batch_size: int = typer.Option(4096, min=1),
    progress_seconds: float = typer.Option(60.0, min=1.0),
) -> None:
    """Freeze pooled evidence and prepare shared-scan-compatible package queries.

    Parameters
    ----------
    launch_root : pathlib.Path
        Completed three-search generation containing ``msfragger_an/COMPLETE.json``.
    baseline_root : pathlib.Path
        Completed pooled catalogue-only generation.
    reference_preparation : pathlib.Path
        Immutable historical package preparation supplying references and taxonomy.
    output : pathlib.Path
        Reserved launch root. Existing unrelated scheduler metadata are preserved.
    workers : int, default=48
        Per-run annotation processes, each pinned to a distinct physical CPU.
    batch_size : int, default=4096
        Maximum accepted PSMs annotated in one bounded in-memory batch.
    progress_seconds : float, default=60.0
        Maximum interval between progress messages during long streaming stages.

    Raises
    ------
    ValueError
        If provenance, cohort, search settings, spectra, or measured censuses disagree.
    RuntimeError
        If invoked outside a Slurm compute allocation.
    """
    started = time.perf_counter()
    launch_root = launch_root.resolve()
    baseline_root = baseline_root.resolve()
    output = output.resolve()
    reference_preparation = reference_preparation.resolve()
    cpus = _physical_cpus(workers)
    output.mkdir(parents=True, exist_ok=True)
    scientific_paths = [
        output / "INPUTS.json",
        output / "fig5_search_assignments_uhgp90.csv",
        output / "fig5_search_assignments_uhgp90_by_run.csv",
        output / "preparation",
        output / "evidence",
        output / "pooled_preparation_work",
        output / "evidence_by_run.parquet",
        output / "queries.parquet",
    ]
    existing = [path for path in scientific_paths if path.exists()]
    if existing:
        raise ValueError(f"Refusing to replace preexisting scientific stage outputs: {existing}")
    configure_logging(output / "prepare.log")
    work = output / "pooled_preparation_work"
    work.mkdir()
    temporary = output / "tmp"
    temporary.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"

    reference_manifest_path = (
        reference_preparation / "PREPARATION.json" if reference_preparation.is_dir() else reference_preparation
    )
    reference_manifest = _read_json(reference_manifest_path)
    if (
        reference_manifest.get("schema") != "package_mapping_preparation/v1"
        or not reference_manifest.get("complete")
        or reference_manifest.get("policy") != queries.POLICY
        or reference_manifest.get("scientific_model") != queries.MODEL
    ):
        raise ValueError("Reference preparation is not the completed canonical package mapping preparation")
    # Historical preparation supplies references, not the regenerated query rules.
    checker = reference_manifest["catalogue_binding"]["component_checker"]
    if not _matches_path(checker, Path(checker["path"])):
        raise ValueError("Historical catalogue component checker source bytes changed")
    for record in (*reference_manifest["references"].values(), *reference_manifest["auxiliary_taxonomy"].values()):
        _check_record(record)

    launch = _read_json(launch_root / "LAUNCH.json")
    plus_completion_path = launch_root / "msfragger_an/COMPLETE.json"
    plus_completion = _read_json(plus_completion_path)
    baseline_completion_path = baseline_root / "standard/COMPLETE.json"
    baseline = _read_json(baseline_completion_path)
    baseline_preflight_path = baseline_root / "preflight/COMPLETE.json"
    baseline_preflight = _read_json(baseline_preflight_path)
    if baseline.get("augmented") is not False or baseline["inputs"] != runner.identity(baseline_preflight_path):
        raise ValueError("Baseline completion does not bind the requested pooled preflight")
    runs = launch["runs"]
    baseline_runs = baseline_preflight["runs"]
    if len(runs) != 48 or len(set(runs)) != 48 or runs != baseline_runs:
        raise ValueError("New AN+ and baseline searches do not bind the same exact ordered 48-run cohort")
    augmented_generation_path = Path(launch["augmented"]["path"]).parent / "COMPLETE.json"
    augmented_generation = _read_json(augmented_generation_path)
    augmented_preflight_path = Path(augmented_generation["inputs"]["path"])
    augmented_preflight = _read_json(augmented_preflight_path)
    if (
        augmented_generation.get("fasta") != launch["augmented"]
        or not _matches_path(augmented_generation["inputs"], augmented_preflight_path)
        or augmented_preflight.get("basis") != launch["reference"]
        or augmented_preflight.get("analysis", {}).get("cohort", {}).get("samples") != runs
        or augmented_generation.get("statistics", {}).get("appended") != launch["augmented_additions"]
    ):
        raise ValueError("Augmented FASTA generation does not bind the exact cohort and canonical catalogue")
    if reference_manifest["catalogue_binding"]["canonical_runs"] != sorted(runs):
        raise ValueError("Pooled cohort differs from the historical canonical catalogue cohort")
    catalogue_records = (
        launch["reference"],
        baseline_preflight["basis"],
        baseline["search_fasta"],
        reference_manifest["catalogue_binding"]["catalogue"],
    )
    if len({_identity_content(record) for record in catalogue_records}) != 1:
        raise ValueError("New and historical searches do not share the identical canonical reference catalogue")
    for record in catalogue_records:
        _check_record(record)
    configuration = _read_json(launch_root / "msfragger_an.json")
    validated = _read_json(launch_root / "msfragger_an/VALIDATED_INPUTS.json")
    if configuration["fasta"] != launch["augmented"] or validated["fasta"] != launch["augmented"]:
        raise ValueError("Completed AN+ search does not bind the launched augmented FASTA")
    mzml = {Path(record["path"]).stem: record for record in configuration["mzml"]}
    validated_mzml = {Path(item["source"]["path"]).stem: item["source"] for item in validated["spectra"]}
    baseline_mzml = {Path(record["path"]).stem: record for record in baseline_preflight["mzml"]}
    if set(mzml) != set(runs) or mzml != validated_mzml:
        raise ValueError("Executed AN+ spectrum inputs differ from the exact launch cohort")
    if {run: _identity_content(record) for run, record in mzml.items()} != {
        run: _identity_content(record) for run, record in baseline_mzml.items()
    }:
        raise ValueError("AN-/AN+ searches do not bind byte-identical spectra")
    for record in mzml.values():
        _check_record(record)
    profile, search_bindings = _validated_settings(launch_root, plus_completion, baseline)
    search_bindings.update(
        anplus_completion=runner.identity(plus_completion_path),
        anplus_configuration=runner.identity(launch_root / "msfragger_an.json"),
        baseline_completion=runner.identity(baseline_completion_path),
        baseline_preflight=runner.identity(baseline_preflight_path),
    )

    plus_psm = _completion_output(plus_completion, "psm.tsv")
    baseline_psm = baseline["psm"]
    if Path(plus_psm["path"]).resolve() != (launch_root / "msfragger_an/stool/psm.tsv").resolve():
        raise ValueError("AN+ completion PSM is outside its completed search")
    if (
        Path(baseline_psm["path"]).resolve()
        != (baseline_root / "standard/verification/search/uhgp90/stool/psm.tsv").resolve()
    ):
        raise ValueError("AN- completion PSM is outside its completed search")
    split_directory = work / "psm_by_run"
    plus_assignment, plus_rows, plus_per_run, plus_decoys = _stream_search(
        plus_psm,
        runs,
        arm="AN+",
        search_arm="uhgp90",
        split_directory=split_directory,
        progress_seconds=progress_seconds,
    )
    baseline_assignment, baseline_rows, baseline_per_run, baseline_decoys = _stream_search(
        baseline_psm,
        runs,
        arm="AN-",
        search_arm="uhgp90_standard",
        split_directory=None,
        progress_seconds=progress_seconds,
    )
    del baseline_per_run
    if (
        baseline_assignment["appended_spectra"]
        or baseline_assignment["appended_sequences"]
        or baseline_assignment["raw_report_counts"]["prediction"]
    ):
        raise ValueError("Catalogue-only AN- search contains primary alphanovo assignments")
    baseline_counts = baseline["counts"]
    if (
        baseline_assignment["raw_report_counts"]["psms"] != baseline_counts["psms"]
        or baseline_assignment["raw_report_counts"]["background"] != baseline_counts["background"]
        or baseline_assignment["raw_report_counts"]["prediction"] != 0
        or baseline_decoys != baseline_counts["decoy"]
    ):
        raise ValueError("Measured AN- search-identification counts differ from its completion")
    assignments_path = output / "fig5_search_assignments_uhgp90.csv"
    assignments_by_run_path = output / "fig5_search_assignments_uhgp90_by_run.csv"
    _write_csv(assignments_path, ASSIGNMENT_COLUMNS, [baseline_assignment, plus_assignment])
    _write_csv(assignments_by_run_path, RUN_ASSIGNMENT_COLUMNS, [*plus_rows, *baseline_rows])
    evidence_identity, queries_identity = _write_memberships(
        output,
        runs,
        plus_per_run,
        {
            source: {
                "accepted": sum(plus_per_run[run][source]["accepted"] for run in runs),
                "members": set().union(*(plus_per_run[run][source]["members"] for run in runs)),
            }
            for source in ("catalogue", "appended")
        },
    )
    population = {
        "kind": "anplus_identifications",
        "search_arm": "uhgp90",
        "peptide_count": plus_assignment["distinct_normalized_sequences"],
        "accepted_psms": plus_assignment["accepted_spectra"],
        "catalogue_psms": plus_assignment["basis_spectra"],
        "appended_psms": plus_assignment["appended_spectra"],
    }
    results = _annotate_all(
        output,
        runs,
        plus_per_run,
        population,
        split_directory,
        mzml,
        profile,
        search_bindings,
        workers,
        cpus,
        batch_size,
        progress_seconds,
    )
    preparation_directory = output / "preparation"
    preparation_directory.mkdir()
    graph_files, prepared_population, forms, query_counts = _build_graph(
        preparation_directory,
        results,
        profile,
        population,
        progress_seconds,
    )
    run_memberships = _run_memberships(plus_per_run)
    inputs = {
        "schema": "pooled_package_mapping_inputs/v1",
        "acceptance": ACCEPTANCE,
        "scientific_model": queries.MODEL,
        "population": population,
        "assignment_counts": plus_assignment,
        "analysis_identity": baseline_preflight["analysis"],
        "searches": {
            "uhgp90": {
                "completion": runner.identity(plus_completion_path),
                "psm": plus_psm,
                "fasta": launch["augmented"],
                "workflow": search_bindings["anplus_workflow"],
                "fragger_params": search_bindings["anplus_fragger_params"],
            },
            "uhgp90_standard": {
                "completion": runner.identity(baseline_completion_path),
                "psm": baseline_psm,
                "fasta": baseline["search_fasta"],
                "workflow": baseline["workflow"],
                "fragger_params": search_bindings["baseline_fragger_params"],
            },
        },
        "augmented_generation": {
            "completion": runner.identity(augmented_generation_path),
            "preflight": runner.identity(augmented_preflight_path),
            "basis": augmented_preflight["basis"],
            "statistics": augmented_generation["statistics"],
        },
        "references": reference_manifest["references"],
        "queries": queries_identity,
        "evidence": evidence_identity,
        "run_memberships": run_memberships,
        "run_evidence": {
            item["sample"]: {"evidence": item["evidence"], "sidecar": item["sidecar"]} for item in results
        },
        "search_assignments": runner.identity(assignments_path),
        "search_assignments_by_run": runner.identity(assignments_by_run_path),
        "catalogue_verification": {
            "new_launch": launch["reference"],
            "baseline_preflight": baseline_preflight["basis"],
            "baseline_completion": baseline["search_fasta"],
            "historical": reference_manifest["catalogue_binding"]["catalogue"],
        },
        "search_settings": search_bindings,
        "decoy_rows_excluded": {"AN-": baseline_decoys, "AN+": plus_decoys},
        "raw_report_counts": {
            "AN-": baseline_assignment["raw_report_counts"],
            "AN+": plus_assignment["raw_report_counts"],
        },
        "producer": runner.identity(__file__),
        "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
        "probability_comparator": ">=",
        "probability_field": "Probability",
        "probability_aggregation": "inclusive reported PSM Probability >= 0.99 in both target search conditions before counting or peptide deduplication",
        "membership_semantics": "Primary Protein assigns each qualifying target PSM to catalogue or appended after the inclusive reported Probability >= 0.99 filter; normalized peptide flags overlap; plotted catalogue-only counts exclude normalized peptides also present in appended.",
    }
    if inputs["analysis_identity"]["cohort"]["samples"] != runs:
        raise ValueError("Published analysis identity does not preserve the exact ordered cohort")
    inputs_path = output / "INPUTS.json"
    runner.write_json(inputs_path, inputs)
    input_identity = runner.identity(inputs_path)
    producers = {
        "alphabet": runner.identity(sys.modules[Alphabet.__module__].__file__),
        "native_runner": runner.identity(runner.__file__),
        "pooled_adapter": runner.identity(__file__),
        "psm_probability": runner.identity(entrapment.__file__),
        "pooled_evidence": runner.identity(evidence.__file__),
        "queries": runner.identity(queries.__file__),
        "file_relations": runner.identity(queries.files.__file__),
        "mass_equivalent": runner.identity(mass_equivalent.__file__),
        "anchor_bag_matcher": runner.identity(anchor_bag_matcher.__file__),
        "peptides": runner.identity(peptides.__file__),
    }
    manifest = {
        "schema": "package_mapping_preparation/v1",
        "complete": True,
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "files": graph_files,
        "input_preparation": input_identity,
        "cohort_input_manifest": input_identity,
        "references": reference_manifest["references"],
        "auxiliary_taxonomy": reference_manifest["auxiliary_taxonomy"],
        "catalogue_binding": {
            key: reference_manifest["catalogue_binding"][key]
            for key in (
                "catalogue",
                "component_checker",
                "components",
                "concatenation_sha256",
                "canonical_runs",
            )
        }
        | {
            "historical_preparation": runner.identity(reference_manifest_path),
            "pooled_search_catalogues": inputs["catalogue_verification"],
        },
        "population": prepared_population,
        "query_counts": query_counts,
        "forms": forms,
        "producers": producers,
        "reference_identity_policy": "historical bound SHA256 and current size/mtime; full FASTA consumption belongs to scan",
        "evidence_identity_policy": "each pooled PSM streamed once; per-run Parquet SHA256 verified during database ingestion",
        "elapsed_seconds": time.perf_counter() - started,
    }
    runner.write_json(preparation_directory / "PREPARATION.json", manifest)
    logger.info(
        "Published pooled preparation: {:,} owners, {:,} normalized peptides, {:,} queries",
        prepared_population["owners"],
        prepared_population["norms"],
        query_counts["total"],
    )


if __name__ == "__main__":
    app()
