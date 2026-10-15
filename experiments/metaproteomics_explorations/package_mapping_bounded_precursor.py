"""Exact owner-specific native precursor routes and selective terminal evidence."""

import fcntl
import hashlib
import math
import multiprocessing
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import suppress
from functools import lru_cache
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils import anchor_bag_matcher, peptides
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import AA_MASS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import isobaric_taxonomy
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
_BATCH_SIZE = 8192
_RESIDUES = frozenset(AA_MASS) - {"L"}
_FREQUENCIES = np.zeros(256, dtype=np.int64)
OWNER_WINDOW_SCHEMA = pa.schema(
    [pa.field("owner_id", pa.int64(), nullable=False)]
    + [pa.field(f"{bound}{index}", pa.int64(), nullable=False) for index in range(4) for bound in ("lower", "upper")]
)
TERMINAL_CANDIDATE_SCHEMA = pa.schema(
    [
        pa.field("reference", pa.string(), nullable=False),
        pa.field("partition", pa.int32(), nullable=False),
        pa.field("partitions", pa.int32(), nullable=False),
        pa.field("query_id", pa.int64(), nullable=False),
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("value", pa.string(), nullable=False),
        pa.field("taxid", pa.int64()),
        pa.field("protein_id", pa.string(), nullable=False),
        pa.field("header", pa.string(), nullable=False),
    ]
)
TERMINAL_EVIDENCE_SCHEMA = pa.schema(
    [
        pa.field("query_id", pa.int64(), nullable=False),
        pa.field("reference", pa.string(), nullable=False),
        pa.field("taxid", pa.int64()),
    ]
)
_SPOOL_SCHEMA = pa.schema([*TERMINAL_CANDIDATE_SCHEMA, pa.field("ordinal", pa.int64(), nullable=False)])


def _elements(kind: str, value: str) -> list:
    if not isinstance(value, str) or not value:
        raise ValueError("Empty finite query")
    if kind == "sequence":
        elements = [normalize_peptide_sequence(value)]
    elif kind == "bag":
        elements = anchor_bag_matcher.parse_pattern(value, normalizer=normalize_peptide_sequence)
    else:
        raise ValueError(f"Unknown finite query kind: {kind!r}")
    if not elements or any(not element or set(element) - _RESIDUES for element in elements):
        raise ValueError(f"Invalid finite query residues: {value!r}")
    return elements


@lru_cache(maxsize=65_536)
def _mass_options(
    base: int, methionines: int, oxidation: int, acetylation: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        tuple(base + count * oxidation for count in range(min(methionines, 3) + 1)),
        tuple(base + acetylation + count * oxidation for count in range(min(methionines, 2) + 1)),
    )


def query_mass_options(kind: str, value: str, profile: dict) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute fixed-point neutral masses for one complete finite query.

    Parameters
    ----------
    kind, value : str
        Package sequence or anchor/bag query. Bag boundaries remain structural;
        composition alone determines precursor mass.
    profile : dict
        The unmodified return value of ``runner.mass_profile()``. Cysteine's
        residue mass already includes fixed CAM, which consumes no PTM slot.

    Returns
    -------
    tuple of tuple of int
        Nonacetylated and acetylated options, respectively. Oxidation uses at
        most one site per M; acetylation consumes one of three total PTM slots.
    """
    if profile.get("MAX_VARIABLE_MODS") != 3:
        raise ValueError("The bounded native precursor policy requires three total variable modifications")
    composition = Counter()
    for element in _elements(kind, value):
        composition.update(element)
    base = profile["WATER"] + sum(profile[f"AA_{residue}"] * count for residue, count in composition.items())
    return _mass_options(base, min(composition["M"], 3), profile["OXIDATION"], profile["ACETYLATION"])


def owner_route(options: tuple[tuple[int, ...], tuple[int, ...]], windows: Sequence[tuple[int, int]]) -> int:
    """Return 0 (impossible), 1 (unrestricted), or 2 (acetyl-required).

    Parameters
    ----------
    options : tuple of tuple of int
        Output of :func:`query_mass_options`.
    windows : sequence of (int, int)
        This owner's closed native precursor windows, never a norm-wide union.

    Returns
    -------
    int
        Unrestricted compatibility takes precedence because the output records
        hit presence/taxonomy, not an exhaustive proteoform witness list.
    """
    for route, masses in enumerate(options, start=1):
        if any(lower <= mass <= upper for mass in masses for lower, upper in windows):
            return route
    return 0


@lru_cache(maxsize=4096)
def _terminal_pattern(value: str) -> anchor_bag_matcher.PreparedPattern | None:
    return anchor_bag_matcher.prepare_pattern(_elements("bag", value), _FREQUENCIES)


def terminal_match(kind: str, value: str, normalized_protein: str) -> bool:
    """Verify a genuine protein-terminal occurrence using package structure.

    Parameters
    ----------
    kind, value : str
        Finite package query, without mass-equivalent expansion at this stage.
    normalized_protein : str
        Complete protein after the scanner's I/L normalization. Only position
        zero or position one after an initial M can support acetylation.

    Returns
    -------
    bool
        Whether a structurally matching eligible occurrence exists. Unsearchable
        bags remain unsearchable. The prepared verifier omits its seed, so that
        anchor is explicitly proven before calling ``_verify``.
    """
    if kind == "sequence":
        query = _elements(kind, value)[0]
        return normalized_protein.startswith(query) or (
            normalized_protein.startswith("M") and normalized_protein.startswith(query, 1)
        )
    if kind != "bag":
        raise ValueError(f"Unknown finite query kind: {kind!r}")
    prepared = _terminal_pattern(value)
    if prepared is None:
        return False
    starts = [
        start
        for start in (0, 1)
        if (start == 0 or normalized_protein.startswith("M"))
        and start + prepared.total_length <= len(normalized_protein)
        and normalized_protein.startswith(prepared.seed_anchor, start + prepared.seed_offset)
    ]
    if not starts:
        return False
    buffer = np.frombuffer(normalized_protein[: prepared.total_length + 1].encode("ascii"), dtype=np.uint8)
    return bool(anchor_bag_matcher._verify(prepared, np.asarray(starts, dtype=np.int64), buffer).size)


def _signature(work: dict) -> str:
    return hashlib.sha256(runner.compact(work).encode()).hexdigest()


def _checkpoint(path: Path, signature: str) -> dict | None:
    if not path.exists():
        return None
    record = runner.read_json(path)
    if record.get("work_sha256") != signature or record.get("complete") is not True:
        raise ValueError(f"Incompatible precursor checkpoint: {path}")
    runner.check_identity_tree(record)
    return record


def _write_rows(writer: pq.ParquetWriter, rows: list[dict], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def load_owner_windows(baseline_preparation: dict, output: Path, memory_gb: int = 1) -> Path:  # noqa: C901, PLR0912, PLR0915 -- exhaustive evidence-address proof
    """Export exact native windows after validating every bound evidence address."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = baseline_preparation["files"]
    for identity in files.values():
        runner.check_identity(identity, digest=True)
    work = {
        "files": files,
        "producer": runner.identity(__file__),
        "file_relations": runner.identity(relations.__file__),
        "native_precursor": runner.identity(runner.__file__),
        "profile": runner.mass_profile(),
    }
    signature = _signature(work)
    marker, destination = output / "OWNER_WINDOWS.json", output / "owner_windows.parquet"
    with (output / ".owner_windows.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if record := _checkpoint(marker, signature):
            return runner.check_identity(record["output"], digest=True)
        emitted, bound_files = 0, []
        progress = queries._Progress(60)
        windows_for_mass = lru_cache(maxsize=8192)(runner.precursor_windows)
        with TemporaryDirectory(prefix="owner-windows-") as scratch:
            root = Path(scratch)
            budget = memory_gb * 1024**3 // 3
            owner_fields = (
                "form_id",
                "evidence_file_id",
                "evidence_row",
                "owner_id",
                "sample",
                "source",
                "spectrum",
                "norm",
            )
            form_fields = ("form_id", "sequence", "mods", "mod_sites")
            owner_schema = pa.schema(
                [pq.read_schema(files["owners.parquet"]["path"]).field(name) for name in owner_fields]
            )
            form_schema = pa.schema(
                [pq.read_schema(files["forms.parquet"]["path"]).field(name) for name in form_fields]
            )
            owners = relations.sort_relation(
                relations.scan_batches(Path(files["owners.parquet"]["path"]), columns=list(owner_fields)),
                owner_schema,
                ("form_id",),
                root / "owners_by_form.parquet",
                memory_bytes=budget,
            )
            forms = relations.sort_relation(
                relations.scan_batches(Path(files["forms.parquet"]["path"]), columns=list(form_fields)),
                form_schema,
                ("form_id",),
                root / "forms.parquet",
                memory_bytes=budget,
            )
            joined_schema = pa.schema([*owner_schema, *list(form_schema)[1:]])
            joined = relations.merge_join(owners, forms, ("form_id",), ("form_id",), joined_schema, memory_bytes=budget)
            addressed = relations.sort_relation(
                joined,
                joined_schema,
                ("evidence_file_id", "evidence_row"),
                root / "addressed.parquet",
                memory_bytes=budget,
            )
            stream = iter(relations.scan_rows(addressed))
            owner = next(stream, None)
            rows = []
            temporary = root / "windows.parquet"
            with pq.ParquetWriter(temporary, OWNER_WINDOW_SCHEMA, compression="zstd") as writer:
                for bound in relations.scan_rows(Path(files["evidence_files.parquet"]["path"])):
                    file_id = bound["file_id"]
                    identity = {key: bound[key] for key in ("path", "sha256", "size", "mtime_ns")}
                    evidence = runner.check_identity(identity, digest=True)
                    bound_files.append(identity)
                    columns = [
                        "sample",
                        "source",
                        "spectrum",
                        "norm",
                        "sequence",
                        "mods",
                        "mod_sites",
                        "observed_neutral_mass",
                    ]
                    offset = 0
                    with pq.ParquetFile(evidence) as parquet:
                        for batch in parquet.iter_batches(batch_size=_BATCH_SIZE, columns=columns, use_threads=False):
                            for index, evidence_row in enumerate(batch.to_pylist(), start=offset):
                                if (
                                    owner is None
                                    or owner["evidence_file_id"] != file_id
                                    or index < owner["evidence_row"]
                                ):
                                    continue
                                if index != owner["evidence_row"] or any(
                                    evidence_row[key] != owner[key] for key in columns[:-1]
                                ):
                                    raise ValueError(f"Owner/evidence identity mismatch: file {file_id}, row {index}")
                                observed = evidence_row["observed_neutral_mass"]
                                if not isinstance(observed, (float, int)) or not math.isfinite(observed):
                                    raise ValueError(f"Invalid observed precursor for owner {owner['owner_id']}")
                                row = {"owner_id": owner["owner_id"]}
                                for index_window, (lower, upper) in enumerate(windows_for_mass(observed)):
                                    row[f"lower{index_window}"], row[f"upper{index_window}"] = lower, upper
                                rows.append(row)
                                emitted += 1
                                owner = next(stream, None)
                                if len(rows) >= _BATCH_SIZE:
                                    _write_rows(writer, rows, OWNER_WINDOW_SCHEMA)
                            offset += batch.num_rows
                            progress.emit("Exported native precursor windows for {:,} owners", emitted)
                    if owner is not None and owner["evidence_file_id"] <= file_id:
                        raise ValueError(f"Owner evidence row outside bound file {file_id}")
                    runner.check_identity(identity)
                _write_rows(writer, rows, OWNER_WINDOW_SCHEMA)
            if owner is not None or emitted != baseline_preparation["population"]["owners"]:
                raise ValueError("Owner precursor export does not cover the complete prepared population")
            relations.external_sort(
                temporary, destination, ("owner_id",), schema=OWNER_WINDOW_SCHEMA, memory_bytes=budget
            )
        for identity in files.values():
            runner.check_identity(identity)
        runner.write_json(
            marker,
            {
                "schema": "bounded_owner_windows/v1",
                "complete": True,
                "work_sha256": signature,
                "work": work,
                "evidence": bound_files,
                "owners": emitted,
                "output": runner.identity(destination),
            },
        )
    return destination


def _candidate_ordinal(row: dict) -> int:
    """Validate the complete native record address before sorting candidates."""
    reference, partition, partitions = row["reference"], row["partition"], row["partitions"]
    record_id = row["record_id"]
    if (
        reference not in {"uniref100", "uhgp90", "human", "crap"}
        or partition is None
        or partitions is None
        or partitions < 1
        or partition < 0
        or partition >= partitions
        or row["query_id"] is None
        or row["query_id"] < 1
        or row["kind"] not in {"sequence", "bag"}
        or not row["value"]
        or not record_id
        or not row["protein_id"]
        or not row["header"]
        or (reference == "uniref100" and (row["taxid"] is None or row["taxid"] <= 0))
        or (reference != "uniref100" and row["taxid"] is not None)
    ):
        raise ValueError("Invalid terminal candidate record identity or geometry")
    prefix = f"{reference}/{partition}/"
    ordinal = record_id.removeprefix(prefix)
    if (
        not record_id.startswith(prefix)
        or not ordinal.isascii()
        or not ordinal.isdecimal()
        or (len(ordinal) > 1 and ordinal.startswith("0"))
        or len(ordinal) > 19
        or int(ordinal) > (1 << 63) - 1
    ):
        raise ValueError("Invalid terminal candidate record identity or geometry")
    return int(ordinal)


def _spool_candidates(  # noqa: C901, PLR0912, PLR0915 -- bounded sorted stream with atomic writer transitions
    files: list[Path], output: Path, workers: int, memory_gb: int, progress: queries._Progress
) -> list[dict]:
    """External-sort once, then stream into single-reader ordinal-ordered parts."""
    for path in files:
        with pq.ParquetFile(path) as parquet:
            for field in TERMINAL_CANDIDATE_SCHEMA:
                if (
                    field.name not in parquet.schema_arrow.names
                    or parquet.schema_arrow.field(field.name).type != field.type
                ):
                    raise ValueError(f"Invalid terminal candidate field: {path}/{field.name}")
    parts = []
    with TemporaryDirectory(prefix="terminal-sort-") as scratch:
        root = Path(scratch)
        budget = memory_gb * 1024**3 // 3

        def checked_batches() -> Iterator[pa.RecordBatch]:
            for source in files:
                for batch in relations.scan_batches(source, columns=TERMINAL_CANDIDATE_SCHEMA.names):
                    rows = batch.to_pylist()
                    ordinals = [_candidate_ordinal(row) for row in rows]
                    yield pa.RecordBatch.from_arrays(
                        [batch.column(name) for name in TERMINAL_CANDIDATE_SCHEMA.names]
                        + [pa.array(ordinals, type=pa.int64())],
                        schema=_SPOOL_SCHEMA,
                    )

        with progress.blocking("checking terminal query identities and sorting complete witnesses"):
            checked = relations.sort_relation(
                checked_batches(),
                _SPOOL_SCHEMA,
                ("query_id", "kind", "value"),
                root / "checked.parquet",
                memory_bytes=budget,
            )
            previous = None
            for row in relations.scan_rows(checked, columns=["query_id", "kind", "value"]):
                current = row["query_id"], row["kind"], row["value"]
                if previous is not None and current[0] == previous[0] and current != previous:
                    raise ValueError("Conflicting terminal query identities")
                previous = current
            keys = (
                "reference",
                "partitions",
                "partition",
                "ordinal",
                "query_id",
                "record_id",
                "kind",
                "value",
                "taxid",
                "protein_id",
                "header",
            )
            sorted_records = relations.external_sort(
                checked, root / "sorted.parquet", keys, schema=_SPOOL_SCHEMA, memory_bytes=budget, unique=True
            )
            reader = relations.scan_batches(sorted_records)
        temporary = root / "part.parquet"
        writer = None
        key = None
        rows = []
        count = 0
        try:
            with progress.blocking("streaming sorted terminal candidate records"):
                for batch in reader:
                    for row in batch.to_pylist():
                        current = (row["reference"], row["partitions"], row["partition"])
                        if current != key:
                            if writer is not None:
                                _write_rows(writer, rows, _SPOOL_SCHEMA)
                                writer.close()
                                writer = None
                                relations._publish(temporary, path)
                                parts.append(
                                    {
                                        "reference": key[0],
                                        "partitions": key[1],
                                        "partition": key[2],
                                        "candidates": runner.identity(path),
                                        "rows": count,
                                    }
                                )
                            key = current
                            directory = output / "candidates" / key[0] / str(key[1])
                            directory.mkdir(parents=True, exist_ok=True)
                            path = directory / f"{key[2]:05d}.parquet"
                            writer = pq.ParquetWriter(temporary, _SPOOL_SCHEMA, compression="zstd")
                            count = 0
                        rows.append(row)
                        count += 1
                        if len(rows) >= _BATCH_SIZE:
                            _write_rows(writer, rows, _SPOOL_SCHEMA)
                    progress.emit("Spooling terminal candidates: {} completed partition streams", len(parts))
            if writer is not None:
                _write_rows(writer, rows, _SPOOL_SCHEMA)
                writer.close()
                writer = None
                relations._publish(temporary, path)
                parts.append(
                    {
                        "reference": key[0],
                        "partitions": key[1],
                        "partition": key[2],
                        "candidates": runner.identity(path),
                        "rows": count,
                    }
                )
        finally:
            if writer is not None:
                writer.close()
    return parts


def _parquet_rows(path: Path) -> Iterator[dict]:
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=_BATCH_SIZE):
            yield from batch.to_pylist()


def _initialize(cpus: tuple[int, ...], counter: Synchronized) -> None:
    with counter.get_lock():
        cpu = cpus[counter.value]
        counter.value += 1
    for task in Path("/proc/self/task").iterdir():
        with suppress(ProcessLookupError):
            os.sched_setaffinity(int(task.name), {cpu})
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _terminal_partition(task: dict) -> dict:  # noqa: C901 -- full-record proof precedes terminal filtering
    reference, partition, partitions = task["reference"], task["partition"], task["partitions"]
    path = runner.check_identity(task["source"])
    candidates_path = runner.check_identity(task["candidates"])
    destination = Path(task["destination"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="terminal-evidence-") as directory:
        temporary = Path(directory) / "evidence.parquet"
        source_rows = _parquet_rows(candidates_path)
        candidate = next(source_rows, None)
        checked = matched = records = 0
        rows = []
        try:
            with pq.ParquetWriter(temporary, TERMINAL_EVIDENCE_SCHEMA, compression="zstd") as writer:
                if candidate is not None:
                    for ordinal, (header, sequence) in enumerate(
                        scan_io._read_fasta_partition(path, partition, partitions)
                    ):
                        records += 1
                        if ordinal < candidate["ordinal"]:
                            continue
                        if ordinal != candidate["ordinal"]:
                            raise ValueError("Terminal candidate ordinals are not monotonically ordered")
                        protein_id = header.split(maxsplit=1)[0] if header.split() else ""
                        taxid = scan_io._uniref_taxid(header) if reference == "uniref100" else None
                        record_id = f"{reference}/{partition}/{ordinal}"
                        normalized = normalize_peptide_sequence(sequence)
                        while candidate is not None and candidate["ordinal"] == ordinal:
                            if (
                                candidate["reference"] != reference
                                or candidate["partitions"] != partitions
                                or candidate["partition"] != partition
                                or candidate["record_id"] != record_id
                                or candidate["header"] != header
                                or candidate["protein_id"] != protein_id
                                or candidate["taxid"] != taxid
                            ):
                                raise ValueError(
                                    f"Terminal candidate does not identify the bound full FASTA record: {record_id}"
                                )
                            checked += 1
                            if terminal_match(candidate["kind"], candidate["value"], normalized):
                                rows.append({"query_id": candidate["query_id"], "reference": reference, "taxid": taxid})
                                matched += 1
                                if len(rows) >= _BATCH_SIZE:
                                    _write_rows(writer, rows, TERMINAL_EVIDENCE_SCHEMA)
                            candidate = next(source_rows, None)
                        if candidate is None:
                            break
                if candidate is not None:
                    raise ValueError(
                        f"Terminal candidate ordinal outside bound FASTA partition: {candidate['record_id']}"
                    )
                _write_rows(writer, rows, TERMINAL_EVIDENCE_SCHEMA)
        finally:
            source_rows.close()
        if checked != task["rows"]:
            raise ValueError("Terminal reread did not consume every candidate")
        runner.check_identity(task["source"])
        runner.check_identity(task["candidates"])
        relations._publish(temporary, destination)
    result = {
        "complete": True,
        "work_sha256": task["work_sha256"],
        "reference": reference,
        "partition": partition,
        "partitions": partitions,
        "records": records,
        "candidates": checked,
        "terminal_hits": matched,
        "output": runner.identity(destination),
    }
    runner.write_json(destination.with_suffix(".complete.json"), result)
    return result


def terminal_evidence(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- checkpointed bounded reference reread
    candidates: Path,
    baseline_preparation: dict,
    output: Path,
    workers: int,
    memory_gb: int,
    progress_seconds: float = 60.0,
) -> Path:
    """Select terminal hits by bounded, record-identity-checked reference rereads.

    Parameters
    ----------
    candidates : pathlib.Path
        One Parquet file or directory recursively containing candidate Parquets
        with :data:`TERMINAL_CANDIDATE_SCHEMA`. ``partitions`` is the originating
        scan's total partition count for this reference. ``record_id`` encodes
        reference/partition/ordinal, never a byte offset. Header and protein ID
        are required to prevent duplicate protein labels from aliasing records.
    baseline_preparation : dict
        Preparation binding immutable reference FASTAs under ``references``.
    output : pathlib.Path
        Checkpoint directory, distinct from the candidate input directory.
    workers, memory_gb : int
        CPU-affinity-bounded partition workers and total external-sort memory.
        Workers stream one sorted candidate partition, not a cohort-wide index.
    progress_seconds : float, optional
        Aggregate and partition progress interval.

    Returns
    -------
    pathlib.Path
        ``terminal_evidence.parquet``: distinct query_id/reference/taxid rows.
        A null taxid preserves non-UniRef reference-presence evidence. No owner
        projection or taxa collapse occurs before genuine terminal verification.
    """
    if workers < 1 or memory_gb < 1:
        raise ValueError("workers and memory_gb must be positive")
    topology = scan_io._topology(workers)
    cpus = tuple(topology["worker_cpus"])
    progress = queries._Progress(progress_seconds)
    candidates, output = Path(candidates).resolve(), Path(output).resolve()
    if output == candidates or candidates in output.parents:
        raise ValueError("Terminal output must not be inside its candidate input")
    files = [candidates] if candidates.is_file() else sorted(candidates.rglob("*.parquet"))
    if not files:
        raise ValueError("Terminal candidates require at least one schema-bearing Parquet")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".terminal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with progress.blocking("binding terminal candidate provenance"):
            inputs = [runner.identity(path) for path in files]
        work = {
            "inputs": inputs,
            "references": baseline_preparation["references"],
            "producer": runner.identity(__file__),
            "matcher": runner.identity(anchor_bag_matcher.__file__),
            "file_relations": runner.identity(relations.__file__),
            "normalizer": runner.identity(peptides.__file__),
            "reader": runner.identity(isobaric_taxonomy.__file__),
        }
        signature = _signature(work)
        marker = output / "TERMINAL_EVIDENCE.json"
        if record := _checkpoint(marker, signature):
            return runner.check_identity(record["output"], digest=True)
        spool_marker = output / "TERMINAL_CANDIDATES.json"
        if record := _checkpoint(spool_marker, signature):
            parts = record["parts"]
        else:
            parts = _spool_candidates(files, output, workers, memory_gb, progress)
            for identity in inputs:
                runner.check_identity(identity)
            runner.write_json(spool_marker, {"complete": True, "work_sha256": signature, "parts": parts})
        references = baseline_preparation["references"]
        for reference in {part["reference"] for part in parts}:
            runner.check_identity(references[reference])
        results, tasks = [], []
        for part in parts:
            destination = (
                output / "parts" / part["reference"] / str(part["partitions"]) / f"{part['partition']:05d}.parquet"
            )
            task = {
                **part,
                "source": references[part["reference"]],
                "destination": str(destination),
                "work_sha256": _signature({"work": signature, "part": part}),
                "progress_seconds": progress_seconds,
            }
            if result := _checkpoint(destination.with_suffix(".complete.json"), task["work_sha256"]):
                results.append(result)
            else:
                tasks.append(task)
        if tasks:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                mp_context=context,
                initializer=_initialize,
                initargs=(cpus, context.Value("i", 0)),
            ) as pool:
                remaining = iter(tasks)
                pending = {
                    pool.submit(_terminal_partition, task)
                    for task in [next(remaining, None) for _ in range(min(workers, len(tasks)))]
                    if task is not None
                }
                while pending:
                    completed, pending = wait(pending, timeout=progress_seconds, return_when=FIRST_COMPLETED)
                    for future in completed:
                        results.append(future.result())
                        if task := next(remaining, None):
                            pending.add(pool.submit(_terminal_partition, task))
                    progress.emit("Terminal evidence: {}/{} partitions complete", len(results), len(parts))
        destination = output / "terminal_evidence.parquet"
        with progress.blocking("deduplicating verified terminal evidence"):
            relations.external_sort(
                [Path(result["output"]["path"]) for result in results],
                destination,
                tuple(TERMINAL_EVIDENCE_SCHEMA.names),
                schema=TERMINAL_EVIDENCE_SCHEMA,
                memory_bytes=memory_gb * 1024**3 // 2,
                unique=True,
            )
        for identity in inputs:
            runner.check_identity(identity)
        for reference in {part["reference"] for part in parts}:
            runner.check_identity(references[reference])
        runner.write_json(
            marker,
            {
                "schema": "bounded_terminal_evidence/v1",
                "complete": True,
                "work_sha256": signature,
                "work": work,
                "cpu": topology,
                "shards": results,
                "output": runner.identity(destination),
            },
        )
    return destination


@app.command("owner-windows")
def owner_windows_command(prepared: Path, output: Path) -> None:
    """Export exact precursor windows from a bound baseline preparation."""
    configure_logging()
    manifest = prepared / "PREPARATION.json" if prepared.is_dir() else prepared
    logger.info("Owner windows: {}", load_owner_windows(runner.read_json(manifest), output))


@app.command("terminal-evidence")
def terminal_evidence_command(  # noqa: PLR0913 -- explicit CLI resource and provenance controls
    candidates: Path, prepared: Path, output: Path, workers: int = 1, memory_gb: int = 1, progress_seconds: float = 60.0
) -> None:
    """Reread only candidate partitions to prove genuine terminal evidence."""
    configure_logging()
    manifest = prepared / "PREPARATION.json" if prepared.is_dir() else prepared
    logger.info(
        "Terminal evidence: {}",
        terminal_evidence(candidates, runner.read_json(manifest), output, workers, memory_gb, progress_seconds),
    )


if __name__ == "__main__":
    app()
