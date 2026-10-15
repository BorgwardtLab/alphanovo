"""Bind native PIN and pepXML ownership to the source-specific offered forms."""

import csv
import hashlib
import json
import math
import multiprocessing
import os
import re
import subprocess
import time
from _hashlib import HASH
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, local
from typing import Annotated

import pyarrow.parquet as pq
import typer
from loguru import logger
from lxml import etree

from experiments.metaproteomics_explorations import file_relations as relations
from scripts.dda_search import assignment_files, peptide_inputs

app = typer.Typer(add_completion=False)
TOKEN = re.compile(r"n\[([\d.]+)\]|([A-Z])(?:\[([\d.]+)\])?")
PIN_FLANKED = re.compile(r"^([A-Z-])\.(.+?)(\d+)\.([A-Z-])$")
CHUNK_BYTES = 16 * 1024 * 1024
MASS_TOLERANCE = 0.0002
XML_OWNER_FIELDS = {
    "protein",
    "protein_descr",
    "peptide_prev_aa",
    "peptide_next_aa",
    "num_tot_proteins",
    "num_tol_term",
    "num_missed_cleavages",
}
PIN_OWNER_FIELDS = {"Label", "Proteins", "Peptide", "ntt", "nmc"}


def _candidate(protein: str) -> bool:
    return protein.removeprefix("rev_").startswith("a|alphanovo")


def _key(sequence: str, *, acetyl: bool, oxidation: list[int]) -> str:
    return json.dumps([sequence.replace("I", "L"), acetyl, sorted(oxidation)], separators=(",", ":"))


def _near(value: float, expected: float) -> bool:
    return math.isclose(value, expected, rel_tol=0, abs_tol=MASS_TOLERANCE)


def _pin_form(peptide: str) -> tuple[str, str, str, str]:
    match = PIN_FLANKED.fullmatch(peptide)
    if match is None:
        raise ValueError(f"Unsupported native PIN peptide: {peptide}")
    previous, core, charge, following = match.groups()
    sequence, oxidation = [], []
    acetyl, position = False, 0
    for token in TOKEN.finditer(core):
        if token.start() != position:
            raise ValueError(f"Unparsed native PIN chemistry: {peptide}")
        nterm, residue, modification = token.groups()
        position = token.end()
        if nterm is not None:
            if sequence or acetyl or not _near(float(nterm), 42.0106):
                raise ValueError(f"Unsupported native PIN terminal modification: {peptide}")
            acetyl = True
            continue
        sequence.append(residue)
        if modification is not None:
            if residue == "M" and _near(float(modification), 15.9949):
                oxidation.append(len(sequence))
            elif not (residue == "C" and _near(float(modification), 57.02146)):
                raise ValueError(f"Unsupported native PIN residue modification: {peptide}")
    if position != len(core) or not sequence:
        raise ValueError(f"Incomplete native PIN chemistry: {peptide}")
    return _key("".join(sequence), acetyl=acetyl, oxidation=oxidation), previous, following, core + charge


def _xml_form(hit: etree._Element) -> str:
    sequence = hit.attrib["peptide"]
    oxidation, acetyl = [], False
    modification = hit.find("{*}modification_info")
    if modification is not None:
        if "mod_nterm_mass" in modification.attrib:
            if not _near(float(modification.attrib["mod_nterm_mass"]), 43.018425):
                raise ValueError("Unsupported native pepXML terminal chemistry")
            acetyl = True
        if "mod_cterm_mass" in modification.attrib:
            raise ValueError("Unsupported native pepXML C-terminal chemistry")
        for residue in modification.findall("{*}mod_aminoacid_mass"):
            site, value = int(residue.attrib["position"]), float(residue.attrib["mass"])
            amino_acid = sequence[site - 1]
            if amino_acid == "M" and _near(value, 147.0354):
                oxidation.append(site)
            elif not (amino_acid == "C" and _near(value, 160.03065)):
                raise ValueError(f"Unsupported native pepXML residue chemistry: {amino_acid} {value}")
    return _key(sequence, acetyl=acetyl, oxidation=oxidation)


def _proteins(row: dict) -> list[str]:
    columns = [row["Proteins"], *row.get(None, [])]
    return list(dict.fromkeys(owner for column in columns for owner in column.split(";") if owner))


def _pin_rows(path: Path) -> Iterator[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"SpecId", "Label", "ScanNr", "rank", "Peptide", "Proteins", "ntt", "nmc"}
        if reader.fieldnames is None or required - set(reader.fieldnames):
            raise ValueError(f"Incomplete native PIN schema: {path}")
        yield from reader


def _outputs(workdir: Path, raw_files: list[Path]) -> list[dict]:
    files, seen = [], set()
    for raw in raw_files:
        if raw.stem in seen:
            raise ValueError("Native assignment population repeats an acquisition basename")
        seen.add(raw.stem)
        record: dict[str, str | Path] = {"run": raw.stem}
        for key, suffix in (("pin", ".pin"), ("pepxml", ".pepXML")):
            matches = list(workdir.rglob(raw.stem + suffix))
            if len(matches) != 1:
                raise ValueError(f"Require one native {key} for {raw.stem}; found {matches}")
            path = matches[0]
            if path.is_symlink() or path.stat().st_nlink != 1 or not path.resolve().is_relative_to(workdir):
                raise ValueError(f"Native assignments require private regular output files: {path}")
            record[key] = path
        files.append(record)
    if not files:
        raise ValueError("Native assignment population is empty")
    return files


def _settings(parameters: Path) -> dict[str, str]:
    fields = {}
    for original in parameters.read_text().splitlines():
        line = original.split("#", 1)[0].strip()
        if not line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in fields:
            raise ValueError("Repeated native parameter")
        fields[key.strip()] = value.strip()
    return fields


def _pin_requests(record: dict) -> Iterator[tuple[str, list[str], tuple]]:
    for row in _pin_rows(record["pin"]):
        form = _pin_form(row["Peptide"])[0]
        owners = _proteins(row)
        if not owners:
            raise ValueError("Native PIN row has no protein annotation")
        charge = PIN_FLANKED.fullmatch(row["Peptide"]).group(3)
        query = (record["run"], row["ScanNr"], row["rank"], charge, form)
        assignment_files.encode_key(query)
        yield form, owners, query


def _xml_requests(record: dict) -> Iterator[tuple[str, list[str], tuple]]:
    for _, query in etree.iterparse(
        str(record["pepxml"]),
        events=("end",),
        tag="{*}spectrum_query",
        resolve_entities=False,
        no_network=True,
        huge_tree=True,
    ):
        for hit in query.findall("{*}search_result/{*}search_hit"):
            form = _xml_form(hit)
            owners = [
                hit.attrib["protein"],
                *(owner.attrib["protein"] for owner in hit.findall("{*}alternative_protein")),
            ]
            yield (
                form,
                owners,
                (
                    record["run"],
                    query.attrib["start_scan"],
                    hit.attrib["hit_rank"],
                    query.attrib["assumed_charge"],
                    form,
                ),
            )
        query.clear()
        while query.getprevious() is not None:
            del query.getparent()[0]


def _requests(population: assignment_files.AssignmentFiles, files: list[dict]) -> dict:
    counts = Counter()

    def rows() -> Iterator[dict]:
        for record in files:
            for kind, requests in (("pin_rows", _pin_requests(record)), ("pepxml_hits", _xml_requests(record))):
                for _form, owners, query in requests:
                    counts[kind] += 1
                    for owner in owners:
                        yield dict(zip(assignment_files.QUERY_FIELDS, query, strict=True)) | {"protein": owner}

    raw = population.root / "row_owners.raw.parquet"
    relations.write_rows(raw, assignment_files.ROW_OWNER_SCHEMA, rows())
    relations.external_sort(
        raw,
        population.row_owners,
        tuple(assignment_files.ROW_OWNER_SCHEMA.names),
        memory_bytes=assignment_files.MEMORY_BYTES,
        unique=True,
    )
    requested = relations.sort_relation(
        (batch.select(["form", "protein"]) for batch in relations.scan_batches(population.row_owners)),
        assignment_files.REQUEST_SCHEMA,
        ("form", "protein"),
        population.requested,
        memory_bytes=assignment_files.MEMORY_BYTES,
        unique=True,
    )
    counts["requested_owner_forms"] = requested.rows
    return dict(counts)


def _fasta(path: Path) -> Iterator[tuple[str, bytes, str]]:
    protein, header, sequence = None, None, []
    with path.open("rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                if protein is not None:
                    assert header is not None
                    yield protein, header, b"".join(sequence).decode("ascii")
                protein = line[1:].split()[0].decode("ascii")
                header, sequence = line, []
            else:
                if protein is None:
                    raise ValueError("Native assignment database is not FASTA")
                sequence.append(line.strip())
        if protein is not None:
            assert header is not None
            yield protein, header, b"".join(sequence).decode("ascii")


@dataclass(frozen=True)
class _InventoryRuntime:
    adapter: Path
    java_home: Path
    fields: dict[str, str]
    workers: int = 1
    heap_gb: int = 8
    native_threads: int = 1


@dataclass(frozen=True)
class _InventoryChunk:
    ordinal: int
    fasta: Path
    proteins: dict[str, str]
    production_profile: dict


class _InventoryReaders:
    def __init__(self, descriptor: dict, workers: int) -> None:
        _positive_resources({"workers": workers})
        self.descriptor, self.workers = descriptor, workers
        self.cache_limit = assignment_files.CACHE_BYTES // workers
        self.local = local()
        self.readers: list[assignment_files.FileKeyLookup] = []
        self.lock = Lock()
        self.closed = False
        self.admitted = 0

    def get(self) -> assignment_files.FileKeyLookup:
        if self.closed:
            raise ValueError("Native inventory reader phase is closed")
        if not hasattr(self.local, "reader"):
            self.local.reader = self._open_reader()
        assignment_files.validate_index_state(self.descriptor, content=False)
        return self.local.reader

    def _open_reader(self) -> assignment_files.FileKeyLookup:
        with self.lock:
            if self.closed:
                raise ValueError("Native inventory reader phase is closed")
            if self.admitted >= self.workers:
                raise MemoryError("Native inventory readers exceed the bounded worker population")
            self.admitted += 1
        try:
            reader = assignment_files.FileKeyLookup(
                self.descriptor, cache_budget=assignment_files._CacheBudget(self.cache_limit)
            )
        except BaseException:
            with self.lock:
                self.admitted -= 1
            raise
        with self.lock:
            closed = self.closed
            if not closed:
                self.readers.append(reader)
        if closed:
            reader.close()
            raise ValueError("Native inventory reader phase is closed")
        return reader

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            readers = list(self.readers)
        with _closing_readers(readers):
            assignment_files.validate_index_state(self.descriptor)


def _closing_readers(readers: list[assignment_files.FileKeyLookup]) -> ExitStack:
    resources = ExitStack()
    for reader in readers:
        resources.callback(reader.close)
    return resources


@dataclass(frozen=True)
class _InventoryContext:
    runtime: _InventoryRuntime
    requests: dict
    global_forms: frozenset[str]
    readers: _InventoryReaders


@dataclass(frozen=True)
class _ChunkRequests:
    path: Path
    owner_forms: frozenset[tuple[str, str]]
    forms: frozenset[str]


@dataclass(frozen=True)
class _NativeExport:
    forms: Path
    audit: dict
    identities: dict
    profile: dict


def _phase_start() -> tuple[float, float]:
    return time.monotonic(), time.thread_time()


def _phase_profile(started: tuple[float, float]) -> dict[str, float]:
    return {"wall_seconds": time.monotonic() - started[0], "cpu_thread_seconds": time.thread_time() - started[1]}


def _positive_resources(values: dict[str, int]) -> None:
    for name, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"Native inventory {name} must be a positive integer")


def validate_inventory_resources(
    *, workers: int, heap_gb: int, native_threads: int, cpus: int, memory_gb: float
) -> None:
    """Validate explicit exporter concurrency against a planned allocation.

    Parameters
    ----------
    workers, heap_gb, native_threads : int
        Concurrent chunks, JVM heap GiB per chunk and native threads per JVM.
    cpus : int
        Effective hardware threads available to the allocation.
    memory_gb : float
        Allocation memory GiB. JVM heaps must leave space for Python and native
        memory; the caller sizes that headroom from representative measurements.
    """
    _positive_resources({"workers": workers, "heap_gb": heap_gb, "native_threads": native_threads, "cpus": cpus})
    if type(memory_gb) not in (int, float) or not math.isfinite(memory_gb) or memory_gb <= 0:
        raise ValueError("Native inventory memory budget must be finite and positive")
    if workers * native_threads > cpus:
        raise ValueError("Concurrent native inventory threads exceed the allocation CPU budget")
    if workers * heap_gb >= memory_gb:
        raise ValueError("Concurrent native inventory heaps leave no allocation memory headroom")


def _inventory_resources(runtime: _InventoryRuntime) -> _InventoryRuntime:
    _positive_resources(
        {"workers": runtime.workers, "heap_gb": runtime.heap_gb, "native_threads": runtime.native_threads}
    )
    affinity = len(os.sched_getaffinity(0))
    if runtime.workers * runtime.native_threads > affinity:
        raise ValueError("Concurrent native inventory threads exceed the effective CPU affinity")
    return runtime


def _freeze_requests(population: assignment_files.AssignmentFiles, destination: Path) -> dict:
    relations.write_batches(destination, assignment_files.REQUEST_SCHEMA, relations.scan_batches(population.requested))
    return peptide_inputs.file_identity(destination)


def _chunk_requests(chunk: _InventoryChunk, context: _InventoryContext) -> _ChunkRequests:
    lookup = context.readers.get()
    requested = frozenset(
        (form, protein) for protein in chunk.proteins for form in lookup.column_values((protein,), "form")
    )
    forms = (
        context.global_forms
        if any(_candidate(protein) for protein in chunk.proteins)
        else frozenset(form for form, _ in requested)
    )
    path = chunk.fasta.with_suffix(".requests.jsonl")
    with path.open("x") as handle:
        handle.writelines(form + "\n" for form in sorted(forms))
    return _ChunkRequests(path, requested, forms)


def _run_native_export(command: list[str], output: Path) -> dict:
    started = time.monotonic()
    with (
        output.with_suffix(".log").open("x") as log,
        subprocess.Popen(  # noqa: S603
            command, stdout=log, stderr=subprocess.STDOUT
        ) as process,
    ):
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    return {
        "command": command,
        "wall_seconds": time.monotonic() - started,
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "peak_rss_kib": usage.ru_maxrss,
        "filesystem_blocks_in": usage.ru_inblock,
        "filesystem_blocks_out": usage.ru_oublock,
    }


def _export_inventory(fasta: Path, runtime: _InventoryRuntime, requests: Path) -> _NativeExport:
    private_parameters = fasta.with_suffix(".params")
    rewritten = dict(runtime.fields)
    rewritten["database_name"] = str(fasta)
    rewritten["num_threads"] = str(runtime.native_threads)
    private_parameters.write_text("".join(f"{key} = {value}\n" for key, value in rewritten.items()))
    output = fasta.with_suffix(".forms.jsonl")
    identities = {
        "requests": peptide_inputs.file_identity(requests),
        "parameters": peptide_inputs.file_identity(private_parameters),
    }
    command = [
        str(runtime.java_home / "bin/java"),
        f"-XX:ActiveProcessorCount={runtime.native_threads}",
        f"-Xmx{runtime.heap_gb}G",
        "-jar",
        str(runtime.adapter),
        "--export-forms",
        str(private_parameters),
        str(output),
        str(requests),
    ]
    profile = _run_native_export(command, output)
    audit_path = Path(str(output) + ".audit.json")
    audit = json.loads(audit_path.read_text())
    if audit["status"] != "complete" or any(audit[name] != identity for name, identity in identities.items()):
        raise ValueError("Filtered native inventory export changed requests or parameters")
    for name, identity in identities.items():
        peptide_inputs.validate_file_identity(identity, f"native inventory export {name}")
    peptide_inputs.validate_file_identity(audit["output"], "filtered native inventory")
    if Path(audit["output"]["path"]) != output.resolve():
        raise ValueError("Filtered native inventory belongs to another chunk")
    identities.update(output=audit["output"], audit=peptide_inputs.file_identity(audit_path))
    return _NativeExport(output, audit, identities, profile)


def _occurrence_info(row: dict, owner: dict, proteins: dict[str, str]) -> str:
    protein = owner["protein_id"]
    sequence = proteins[protein]
    start, end = owner["start0"], owner["end0"]
    if sequence[start:end].replace("I", "L") != row["sequence"].replace("I", "L"):
        raise ValueError("Native ownership inventory changed the frozen source sequence")
    if _candidate(protein) and (
        not sequence.startswith("XK") or start != 2 or end != len(sequence) or owner["protein_nterm"] or row["acetyl"]
    ):
        raise ValueError("Native AlphaNovo ownership is not the offered whole internal parent")
    return json.dumps(
        {
            "start0": start,
            "end0": end,
            "previous": sequence[start - 1] if start else "-",
            "following": sequence[end] if end < len(sequence) else "-",
            "ntt": 2,
            "nmc": sum(residue in "KR" for residue in row["sequence"][:-1]),
            "protein_nterm": owner["protein_nterm"],
        },
        separators=(",", ":"),
    )


def _filter_inventory(
    output: Path,
    chunk: _InventoryChunk,
    context: _InventoryContext,
    requested: _ChunkRequests,
    exported: _NativeExport,
) -> Counter:
    counts = Counter()

    def rows() -> Iterator[dict]:
        with exported.forms.open() as handle:
            for line in handle:
                row = json.loads(line)
                form = _key(row["sequence"], acetyl=row["acetyl"], oxidation=row["oxidation_sites"])
                if form not in requested.forms:
                    raise ValueError("Filtered native inventory emitted an unrequested chemical form")
                counts["exported_forms"] += 1
                counts["exported_occurrences"] += len(row["occurrences"])
                for owner in row["occurrences"]:
                    protein = owner["protein_id"]
                    if protein not in chunk.proteins:
                        raise ValueError("Filtered native inventory emitted a foreign source accession")
                    if (form, protein) not in requested.owner_forms and not (
                        _candidate(protein) and form in context.global_forms
                    ):
                        continue
                    counts["requested_native_occurrences"] += 1
                    yield {
                        "form": form,
                        "protein": protein,
                        "start": owner["start0"],
                        "info": _occurrence_info(row, owner, chunk.proteins),
                    }

    raw = output.with_suffix(".raw.parquet")
    relations.write_rows(raw, assignment_files.OFFERED_SCHEMA, rows())
    relations.external_sort(
        raw, output, ("form", "protein", "start"), memory_bytes=assignment_files.MEMORY_BYTES, unique=True
    )
    raw.unlink()
    return counts


def _validate_export_census(exported: _NativeExport, requests: Path, counts: Counter) -> None:
    with requests.open() as handle:
        requested_count = sum(1 for _ in handle)
    census = exported.audit
    if set(census["counts"]) != {
        "native_occurrences",
        "reference_occurrences",
        "retained_parents",
        "eligible_parents",
        "unique_forms",
    }:
        raise ValueError("Filtered native inventory has an incomplete full census")
    for value in (
        *census["counts"].values(),
        census["requested_forms"],
        census["exported_forms"],
        census["exported_occurrences"],
    ):
        if type(value) is not int or value < 0:
            raise ValueError("Filtered native inventory has an invalid full census")
    if census["requested_forms"] != requested_count:
        raise ValueError("Filtered native inventory changed the complete requested form population")
    if (
        counts["exported_forms"] != census["exported_forms"]
        or counts["exported_occurrences"] != census["exported_occurrences"]
    ):
        raise ValueError("Filtered native inventory lost exported forms or occurrences")
    if not 0 <= census["exported_forms"] <= census["counts"]["unique_forms"]:
        raise ValueError("Filtered native inventory exceeds the full native form census")


def _inventory_chunk(chunk: _InventoryChunk, context: _InventoryContext) -> dict:
    started = _phase_start()
    requested = _chunk_requests(chunk, context)
    request_profile = _phase_profile(started)
    exported = _export_inventory(chunk.fasta, context.runtime, requested.path)
    rows_path = chunk.fasta.with_suffix(".offered.parquet")
    started = _phase_start()
    counts = _filter_inventory(rows_path, chunk, context, requested, exported)
    _validate_export_census(exported, requested.path, counts)
    with pq.ParquetFile(rows_path) as reader:
        offered = reader.metadata.num_rows
    filtering_profile = _phase_profile(started)
    native_counts = Counter(native_forms=exported.audit["counts"]["unique_forms"])
    if counts["requested_native_occurrences"]:
        native_counts["requested_native_occurrences"] = counts["requested_native_occurrences"]
    result: dict = {
        "ordinal": chunk.ordinal,
        "database": peptide_inputs.file_identity(chunk.fasta),
        "parameters": exported.identities["parameters"],
        "native_forms": exported.identities["output"],
        "requests": exported.identities["requests"],
        "request_relation": context.requests["identity"],
        "export_audit": exported.identities["audit"],
        "export_census": exported.audit,
        "counts": dict(native_counts),
        "offered_rows": offered,
        "offered": peptide_inputs.file_identity(rows_path),
        "profile": {
            "fasta_production": chunk.production_profile,
            "request_selection": request_profile,
            "native_export": exported.profile,
            "filtering": filtering_profile,
        },
    }
    logger.info("Verified native assignment inventory chunk {}: {}", chunk.fasta.name, native_counts)
    return result


def _inventory_chunks(
    database: Path, directory: Path, requested: set[str], coverage: dict
) -> Iterator[_InventoryChunk]:
    started = _phase_start()
    remaining = set(requested)
    chunk, size, an_counts, ordinal = {}, 0, Counter(), 0
    fasta = directory / "chunk-00000.faa"
    handle = fasta.open("xb")
    try:
        for protein, header, sequence in _fasta(database):
            whole_an = _candidate(protein)
            if protein not in requested and not whole_an:
                continue
            if protein in requested and protein not in remaining:
                raise ValueError(f"Native database repeats a mapped accession: {protein}")
            remaining.discard(protein)
            if whole_an:
                an_counts["decoys" if protein.startswith("rev_") else "targets"] += 1
            chunk[protein] = sequence
            handle.write(header.rstrip(b"\r\n") + b"\n" + sequence.encode("ascii") + b"\n")
            size += len(header) + len(sequence) + 1
            if size >= CHUNK_BYTES:
                handle.close()
                yield _InventoryChunk(ordinal, fasta, chunk, _phase_profile(started))
                started = _phase_start()
                ordinal += 1
                chunk, size = {}, 0
                fasta = directory / f"chunk-{ordinal:05}.faa"
                handle = fasta.open("xb")
        handle.close()
        if remaining:
            raise ValueError(f"Native output names accessions absent from its database: {sorted(remaining)[:10]}")
        if chunk:
            yield _InventoryChunk(ordinal, fasta, chunk, _phase_profile(started))
        else:
            fasta.unlink()
    finally:
        handle.close()
    coverage.update(
        complete_requested_accession_coverage=True,
        requested_accessions=len(requested),
        complete_alphanovo_parent_coverage=dict(an_counts),
    )


def _merge_inventory_chunk(writer: pq.ParquetWriter, chunk: dict) -> None:
    offered = chunk["offered"]
    peptide_inputs.validate_file_identity(offered, "private offered inventory")
    with pq.ParquetFile(offered["path"]) as source:
        if source.metadata.num_rows != chunk["offered_rows"] or not source.schema_arrow.equals(
            assignment_files.OFFERED_SCHEMA
        ):
            raise ValueError("Private offered inventory row census changed")
        for batch in source.iter_batches(batch_size=65536, use_threads=False):
            writer.write_batch(batch)


def _inventory(
    population: assignment_files.AssignmentFiles, database: Path, directory: Path, runtime: _InventoryRuntime
) -> dict:
    started = _phase_start()
    runtime = _inventory_resources(runtime)
    request_identity = _freeze_requests(population, directory / "requests.parquet")
    requests = {
        "identity": request_identity,
        "lookup": assignment_files.build_index(
            Path(request_identity["path"]), ("protein",), directory / "request_index"
        ),
    }
    requested = {row["protein"] for row in relations.scan_rows(population.requested, columns=["protein"])}
    global_forms = frozenset(row["form"] for row in relations.scan_rows(population.requested, columns=["form"]))
    preparation_profile = _phase_profile(started)
    readers = _InventoryReaders(requests["lookup"], runtime.workers)
    context = _InventoryContext(runtime, requests, global_forms, readers)
    chunks, coverage, pending = [], {}, deque()
    max_inflight = runtime.workers * 2
    merge_profile = Counter()
    started = _phase_start()
    raw = directory / "offered.raw.parquet"
    with (
        closing(readers),
        pq.ParquetWriter(raw, assignment_files.OFFERED_SCHEMA, compression="zstd") as writer,
        closing(_inventory_chunks(database, directory, requested, coverage)) as producer,
        ThreadPoolExecutor(max_workers=runtime.workers) as pool,
    ):
        for chunk in producer:
            pending.append(pool.submit(_inventory_chunk, chunk, context))
            if len(pending) == max_inflight:
                _consume_inventory_chunk(writer, pending, chunks, merge_profile)
        while pending:
            _consume_inventory_chunk(writer, pending, chunks, merge_profile)
    offered = relations.external_sort(
        raw, population.offered, ("form", "protein", "start"), memory_bytes=assignment_files.MEMORY_BYTES, unique=True
    )
    peptide_inputs.validate_file_identity(request_identity, "consumed immutable inventory requests")
    return {
        **coverage,
        "chunks": chunks,
        "offered_owner_forms": offered.rows,
        "requests": request_identity,
        "resources": {
            "workers": runtime.workers,
            "native_threads_per_worker": runtime.native_threads,
            "java_heap_gib_per_worker": runtime.heap_gb,
            "max_inflight_chunks": max_inflight,
            "affinity_cpus": len(os.sched_getaffinity(0)),
        },
        "profile": {
            "preparation": preparation_profile,
            "inventory": _phase_profile(started),
            "merge": dict(merge_profile),
        },
    }


def _consume_inventory_chunk(
    writer: pq.ParquetWriter, pending: deque[Future], chunks: list[dict], profile: Counter
) -> None:
    chunk = pending.popleft().result()
    if chunk["ordinal"] != len(chunks):
        raise ValueError("Native inventory merge changed deterministic FASTA chunk order")
    started = _phase_start()
    _merge_inventory_chunk(writer, chunk)
    for name in ("database", "parameters", "native_forms", "requests", "export_audit", "offered"):
        Path(chunk[name]["path"]).unlink()
    Path(chunk["native_forms"]["path"]).with_suffix(".log").unlink()
    profile.update(_phase_profile(started))
    chunks.append(chunk)


def _digest(digest: HASH, value: dict) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)


def _xml_score(hit: etree._Element) -> dict:
    return {
        "attributes": {key: value for key, value in hit.attrib.items() if key not in XML_OWNER_FIELDS},
        "chemistry": _xml_form(hit),
        "scores": [dict(score.attrib) for score in hit.findall("{*}search_score")],
        "modifications": [
            dict(element.attrib) for parent in hit.findall("{*}modification_info") for element in parent.iter()
        ],
    }


def _row_owners(
    population: assignment_files.AssignmentFiles,
    query: tuple[str, str, str, str, str],
    original: list[str],
    eligible: dict,
) -> list[str]:
    reported = population.row_proteins(query)
    whole_an = sorted(protein for protein in eligible if _candidate(protein))
    return [protein for protein in dict.fromkeys([*original, *reported, *whole_an]) if protein in eligible]


def _normalize_xml_hit(
    element: etree._Element,
    run: str,
    population: assignment_files.AssignmentFiles,
    owners: Callable[[str], dict],
    counts: Counter,
) -> dict:
    before = _xml_score(element)
    form = before["chemistry"]
    alternatives = element.findall("{*}alternative_protein")
    original = [element.attrib["protein"], *(owner.attrib["protein"] for owner in alternatives)]
    eligible = owners(form)
    query = element.getparent().getparent()
    valid = _row_owners(
        population,
        (run, query.attrib["start_scan"], element.attrib["hit_rank"], query.attrib["assumed_charge"], form),
        original,
        eligible,
    )
    for protein in set(original) - set(valid):
        counts["AN" if _candidate(protein) else "reference"] += 1
    if not valid:
        raise ValueError(f"Native pepXML hit has no offered source: {run} {form}")
    primary = valid[0]
    info = eligible[primary]
    element.attrib.update(
        {
            "protein": primary,
            "protein_descr": "",
            "num_tot_proteins": str(len(valid)),
            "peptide_prev_aa": info["previous"],
            "peptide_next_aa": info["following"],
            "num_tol_term": str(info["ntt"]),
            "num_missed_cleavages": str(info["nmc"]),
        }
    )
    for alternative in alternatives:
        element.remove(alternative)
    for index, protein in enumerate(valid[1:]):
        metadata = eligible[protein]
        alternative = etree.Element(
            element.tag.replace("search_hit", "alternative_protein"),
            protein=protein,
            protein_descr="",
            peptide_prev_aa=metadata["previous"],
            peptide_next_aa=metadata["following"],
            num_tol_term=str(metadata["ntt"]),
        )
        element.insert(index, alternative)
    if _xml_score(element) != before:
        raise ValueError("Native pepXML source correction changed scoring or chemical form")
    population.record_primary(
        (run, query.attrib["start_scan"], element.attrib["hit_rank"], query.attrib["assumed_charge"], form),
        primary,
        valid,
    )
    return {"query": dict(query.attrib), "hit": before}


def _normalize_xml(
    path: Path, run: str, population: assignment_files.AssignmentFiles, owners: Callable[[str], dict], counts: Counter
) -> tuple[dict, Path]:
    identity = peptide_inputs.file_identity(path)
    partial = population.root / (path.name + ".normalized")
    population.begin_xml()
    digest, hits = hashlib.sha256(), 0
    root_context, run_context = None, None
    with partial.open("xb") as handle, etree.xmlfile(handle, encoding="UTF-8") as output:
        output.write_declaration()
        for event, element in etree.iterparse(
            str(path), events=("start", "end"), resolve_entities=False, no_network=True, huge_tree=True
        ):
            name = etree.QName(element).localname
            if event == "start":
                if name == "msms_pipeline_analysis":
                    root_context = output.element(element.tag, element.attrib, nsmap=element.nsmap)
                    root_context.__enter__()
                    # FragPipe inserts Percolator metadata after the physical container opening line.
                    output.write("\n")
                elif name == "msms_run_summary":
                    run_context = output.element(element.tag, element.attrib)
                    run_context.__enter__()
                    output.write("\n")
                continue
            if name == "search_hit":
                _digest(digest, _normalize_xml_hit(element, run, population, owners, counts))
                hits += 1
            elif name == "msms_run_summary":
                run_context.__exit__(None, None, None)
                output.write("\n")
                run_context = None
                element.clear()
            elif name == "msms_pipeline_analysis":
                root_context.__exit__(None, None, None)
                root_context = None
            elif element.getparent() is not None and etree.QName(element.getparent()).localname in {
                "msms_run_summary",
                "msms_pipeline_analysis",
            }:
                output.write(element, pretty_print=True)
                element.clear()
                while element.getprevious() is not None:
                    del element.getparent()[0]
    population.finish_xml()
    peptide_inputs.validate_file_identity(identity, "raw native pepXML")
    return {"input": identity, "counts": {"hits": hits}, "score_fingerprint": digest.hexdigest()}, partial


def _normalize_pin_row(
    row: dict, run: str, population: assignment_files.AssignmentFiles, owners: Callable[[str], dict], tallies: dict
) -> None:
    rejected, labels, counts = tallies["rejected"], tallies["labels"], tallies["counts"]
    form, previous, following, core = _pin_form(row["Peptide"])
    scores = {name: value for name, value in row.items() if name is not None and name not in PIN_OWNER_FIELDS}
    protected = {"scores": scores, "form": form, "core": core}
    _digest(tallies["digest"], protected)
    original = _proteins(row)
    eligible = owners(form)
    charge = PIN_FLANKED.fullmatch(row["Peptide"]).group(3)
    query = (run, row["ScanNr"], row["rank"], charge, form)
    valid = _row_owners(population, query, original, eligible)
    for protein in set(original) - set(valid):
        rejected["AN" if _candidate(protein) else "reference"] += 1
    if not valid:
        raise ValueError(f"Native PIN row has no offered source: {run} {row['SpecId']} {form}")
    primary = population.primary(query)
    if primary is not None:
        position, annotation = primary
        if set(json.loads(annotation["owners"])) != set(valid):
            raise ValueError(f"Native PIN/pepXML disagree about offered owners: {run} {row['SpecId']}")
        protein = annotation["protein"]
        counts["pepxml_joined_rows"] += 1
        population.pin_counts[position] += 1
    else:
        matching = [
            protein
            for protein in valid
            if eligible[protein]["previous"] == previous and eligible[protein]["following"] == following
        ]
        protein = (matching or valid)[0]
    info = eligible[protein]
    labels["before"][row["Label"]] += 1
    label = "1" if any(not owner.startswith("rev_") for owner in valid) else "-1"
    counts["label_changes"] += row["Label"] != label
    labels["after"][label] += 1
    row.update(
        Label=label,
        Proteins=";".join(valid) + ";",
        ntt=str(info["ntt"]),
        nmc=str(info["nmc"]),
        Peptide=f"{info['previous']}.{core}.{info['following']}",
    )
    row.pop(None, None)
    corrected_form, _, _, corrected_core = _pin_form(row["Peptide"])
    if {
        "scores": {name: value for name, value in row.items() if name not in PIN_OWNER_FIELDS},
        "form": corrected_form,
        "core": corrected_core,
    } != protected:
        raise ValueError("Native PIN source correction changed scoring, charge or chemical form")
    counts["rows"] += 1


def _normalize_pin(
    path: Path, run: str, population: assignment_files.AssignmentFiles, owners: Callable[[str], dict], tallies: dict
) -> tuple[dict, Path]:
    identity = peptide_inputs.file_identity(path)
    partial = population.root / (path.name + ".normalized")
    digest = hashlib.sha256()
    counts = Counter({"rows": 0, "pepxml_joined_rows": 0, "label_changes": 0})
    row_tallies = tallies | {"digest": digest, "counts": counts}
    with (
        path.open(newline="", encoding="utf-8") as original,
        partial.open("x", newline="", encoding="utf-8") as corrected,
    ):
        reader = csv.DictReader(original, delimiter="\t")
        writer = csv.DictWriter(corrected, fieldnames=reader.fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in reader:
            _normalize_pin_row(row, run, population, owners, row_tallies)
            writer.writerow(row)
    peptide_inputs.validate_file_identity(identity, "raw native PIN")
    return {"input": identity, "counts": dict(counts), "score_fingerprint": digest.hexdigest()}, partial


def validate_native_join_counts(record: dict) -> None:
    """Validate separate PIN and pepXML populations and their exact shared hits.

    Parameters
    ----------
    record : dict
        One acquisition's ownership proof, including independent total and
        unmatched counts for both native formats.
    """
    pin, xml = record["pin"]["counts"], record["pepxml"]["counts"]
    rows, hits = pin["rows"], xml["hits"]
    joined_rows, joined_hits = pin["pepxml_joined_rows"], xml["pin_joined_hits"]
    counts = [rows, hits, joined_rows, joined_hits, pin["pepxml_unjoined_rows"], xml["pin_unjoined_hits"]]
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("Native PIN/pepXML join has an invalid row census")
    if joined_rows + pin["pepxml_unjoined_rows"] != rows or joined_hits + xml["pin_unjoined_hits"] != hits:
        raise ValueError("Native PIN/pepXML join does not preserve both independent populations")
    if joined_hits > joined_rows or (joined_hits == 0) != (joined_rows == 0):
        raise ValueError("Native PIN/pepXML exact shared-hit census is inconsistent")


def _complete_join_counts(population: assignment_files.AssignmentFiles, run: str, pin: dict, xml: dict) -> None:
    hits, joined_hits, joined_rows = population.join_counts()
    if hits != xml["counts"]["hits"] or joined_rows != pin["counts"]["pepxml_joined_rows"]:
        raise ValueError(f"Native PIN/pepXML exact shared-hit accounting changed: {run}")
    pin["counts"]["pepxml_unjoined_rows"] = pin["counts"]["rows"] - joined_rows
    xml["counts"].update(pin_joined_hits=joined_hits, pin_unjoined_hits=hits - joined_hits)
    validate_native_join_counts({"pin": pin, "pepxml": xml})


def _publish_native_outputs(
    inputs: dict, proofs: list[dict], files: list[dict], staged: list[tuple[Path, Path]]
) -> None:
    # Every input and every acquisition population is verified before replacing
    # any private raw output; failure leaves the original raw population intact.
    for name, identity in inputs.items():
        peptide_inputs.validate_file_identity(identity, f"native ownership {name}")
    for proof in proofs:
        for name in ("pin", "pepxml"):
            peptide_inputs.validate_file_identity(proof[name]["input"], f"native ownership {name}")
    for partial, destination in staged:
        relations._publish(partial, destination)
    for proof, record in zip(proofs, files, strict=True):
        for name in ("pin", "pepxml"):
            proof[name]["output"] = peptide_inputs.file_identity(record[name])


def _read_assignment_certificate(certificate: Path, parameters: Path, adapter: Path, raw_files: list[Path]) -> dict:
    result = json.loads(certificate.read_text())
    if result["schema"] != "dda_native_assignments/v1" or result["status"] != "complete" or result["rows_dropped"] != 0:
        raise ValueError("Existing native assignment certificate is incomplete")
    if [record["run"] for record in result["files"]] != [raw.stem for raw in raw_files]:
        raise ValueError("Existing native assignment certificate belongs to a different acquisition population")
    expected = {
        "parameters": parameters,
        "adapter": adapter,
        "producer": Path(__file__),
        "peptide_inputs_producer": Path(peptide_inputs.__file__),
        "assignment_files_producer": Path(assignment_files.__file__),
        "file_relations_producer": Path(relations.__file__),
    }
    if set(result["inputs"]) != set(expected) | {"database", "java"}:
        raise ValueError(
            "Existing native assignment certificate omits its complete input and scientific producer closure"
        )
    if Path(result["inputs"]["database"]["path"]).resolve() != Path(_settings(parameters)["database_name"]).resolve():
        raise ValueError("Existing native assignment certificate binds another source FASTA")
    for name, path in expected.items():
        if peptide_inputs.file_identity(path) != result["inputs"][name]:
            raise ValueError(f"Existing native assignment certificate has different {name}")
    for name, identity in result["inputs"].items():
        peptide_inputs.validate_file_identity(identity, f"native assignment {name}")
    for record in result["files"]:
        validate_native_join_counts(record)
        for kind in ("pin", "pepxml"):
            peptide_inputs.validate_file_identity(record[kind]["output"], "corrected native output")
    peptide_inputs.validate_file_identity(result["inventory"]["offered_forms"], "native offered-form inventory")
    return result


def validate_assignment_certificate(workdir: Path, parameters: Path, adapter: Path, raw_files: list[Path]) -> dict:
    """Verify a completed ownership proof and every corrected native output.

    Parameters
    ----------
    workdir, parameters, adapter : pathlib.Path
        Private workspace and the executed native definition and adapter.
    raw_files : list of pathlib.Path
        Complete acquisition population in manifest order.

    Returns
    -------
    dict
        Verified complete zero-row-loss ownership certificate.
    """
    root = workdir.resolve(strict=True)
    result = _read_assignment_certificate(root / "NATIVE_ASSIGNMENTS.json", parameters, adapter, raw_files)
    for record in result["files"]:
        for kind in ("pin", "pepxml"):
            output = Path(record[kind]["output"]["path"])
            if not output.resolve().is_relative_to(root) or not record[kind]["score_fingerprint"]:
                raise ValueError("Native ownership proof lacks private scoring preservation evidence")
    return result


def _owner_files(root: Path) -> assignment_files.AssignmentFiles:
    return assignment_files.AssignmentFiles(root)


def _durable_inventory(population: assignment_files.AssignmentFiles, workdir: Path) -> dict:
    path = workdir / "native_assignment_inventory.jsonl"
    partial = population.root / "native_assignment_inventory.jsonl"
    with partial.open("x") as handle:
        for row in relations.scan_rows(population.offered):
            handle.write(
                json.dumps(
                    {"form": json.loads(row["form"]), "protein": row["protein"], "occurrence": json.loads(row["info"])},
                    separators=(",", ":"),
                )
                + "\n"
            )
        handle.flush()
        os.fsync(handle.fileno())
    relations._publish(partial, path, exclusive=True)
    return peptide_inputs.file_identity(path)


def _normalize_files(
    population: assignment_files.AssignmentFiles, files: list[dict], tallies: dict
) -> tuple[list[dict], list[tuple]]:
    @lru_cache(maxsize=16384)
    def owners(form: str) -> dict:
        return population.offered_owners(form)

    proofs, staged = [], []
    for record in files:
        xml, xml_partial = _normalize_xml(record["pepxml"], record["run"], population, owners, tallies["rejected"])
        pin, pin_partial = _normalize_pin(record["pin"], record["run"], population, owners, tallies)
        _complete_join_counts(population, record["run"], pin, xml)
        proofs.append({"run": record["run"], "pin": pin, "pepxml": xml})
        staged.extend(((xml_partial, record["pepxml"]), (pin_partial, record["pin"])))
    population.validate_lookups()
    return proofs, staged


def _acquisition_tasks(function: Callable, tasks: Iterator[tuple], workers: int) -> Iterator[dict]:
    assert workers > 0
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for task in tasks:
            pending.append(pool.submit(function, *task))
            if len(pending) == 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _acquisition_requests(ordinal: int, record: dict, directory: Path) -> dict:
    root = directory / f"acquisition-{ordinal:05d}"
    started = _phase_start()
    with closing(_owner_files(root)) as population:
        requests = _requests(population, [record])
    return {
        "ordinal": ordinal,
        "record": record,
        "root": root,
        "requests": requests,
        "profile": _phase_profile(started),
    }


def _parallel_requests(
    population: assignment_files.AssignmentFiles,
    files: list[dict],
    directory: Path,
    workers: int,
) -> tuple[dict, list[dict]]:
    counts, acquisitions = Counter(), []
    tasks = ((ordinal, record, directory) for ordinal, record in enumerate(files))
    for acquisition in _acquisition_tasks(_acquisition_requests, tasks, workers):
        assert acquisition["ordinal"] == len(acquisitions)
        counts.update({key: value for key, value in acquisition["requests"].items() if key != "requested_owner_forms"})
        acquisitions.append(acquisition)
    requested = relations.sort_relation(
        (
            batch
            for acquisition in acquisitions
            for batch in relations.scan_batches(acquisition["root"] / "requested.parquet")
        ),
        assignment_files.REQUEST_SCHEMA,
        ("form", "protein"),
        population.requested,
        memory_bytes=assignment_files.MEMORY_BYTES,
        unique=True,
    )
    counts["requested_owner_forms"] = requested.rows
    assert len(acquisitions) == len(files)
    return dict(counts), acquisitions


def _acquisition_normalization(acquisition: dict, offered: dict) -> dict:
    started = _phase_start()
    rejected = Counter()
    labels = {"before": Counter(), "after": Counter()}
    with closing(_owner_files(acquisition["root"])) as population:
        population.prepare_lookups(offered)
        proofs, staged = _normalize_files(population, [acquisition["record"]], {"rejected": rejected, "labels": labels})
    assert len(proofs) == 1
    assert len(staged) == 2
    return {
        "ordinal": acquisition["ordinal"],
        "proof": proofs[0],
        "staged": staged,
        "rejected": rejected,
        "labels": labels,
        "profile": _phase_profile(started),
    }


def _parallel_normalization(
    acquisitions: list[dict], offered: dict, workers: int, tallies: dict
) -> tuple[list[dict], list[tuple], list[dict]]:
    proofs, staged, profiles = [], [], []
    tasks = ((acquisition, offered) for acquisition in acquisitions)
    for normalized in _acquisition_tasks(_acquisition_normalization, tasks, workers):
        assert normalized["ordinal"] == len(proofs)
        proofs.append(normalized["proof"])
        staged.extend(normalized["staged"])
        tallies["rejected"].update(normalized["rejected"])
        for name, counts in normalized["labels"].items():
            tallies["labels"][name].update(counts)
        profiles.append({"run": normalized["proof"]["run"], **normalized["profile"]})
    assert len(proofs) == len(acquisitions)
    assert len(staged) == 2 * len(proofs)
    return proofs, staged, profiles


def _normalize_population(
    files: list[dict],
    database: Path,
    workdir: Path,
    runtime: _InventoryRuntime,
    directory: Path,
) -> tuple[dict, list[tuple]]:
    runtime = _inventory_resources(runtime)
    workers = min(runtime.workers, len(files))
    rejected, labels, profile = Counter(), {"before": Counter(), "after": Counter()}, {}
    with closing(_owner_files(directory / "owners")) as population:
        started = _phase_start()
        if workers > 1:
            requests, acquisitions = _parallel_requests(population, files, directory, workers)
            profile["acquisition_requests"] = [
                {"run": item["record"]["run"], **item["profile"]} for item in acquisitions
            ]
        else:
            acquisitions = []
            requests = _requests(population, files)
        profile["requests"] = _phase_profile(started)
        started = _phase_start()
        inventory = _inventory(population, database, directory, runtime)
        profile["inventory"] = _phase_profile(started)
        inventory["execution_inputs_retained"] = False
        started = _phase_start()
        tallies = {"rejected": rejected, "labels": labels}
        if workers > 1:
            descriptor = assignment_files.build_index(population.offered, ("form",), directory / "offered_index")
            proofs, staged, profiles = _parallel_normalization(acquisitions, descriptor, workers, tallies)
            profile["acquisition_normalization"] = profiles
        else:
            population.prepare_lookups()
            proofs, staged = _normalize_files(population, files, tallies)
        if workers > 1:
            assignment_files.validate_index_state(descriptor)
        population.validate_lookups()
        profile["normalization"] = _phase_profile(started)
        profile["acquisition_workers"] = workers
        profile["max_inflight_acquisitions"] = 2 * workers if workers > 1 else 1
        started = _phase_start()
        inventory["offered_forms"] = _durable_inventory(population, workdir)
        profile["durable_inventory"] = _phase_profile(started)
    return {
        "requests": requests,
        "inventory": inventory,
        "files": proofs,
        "label_counts": {name: dict(counts) for name, counts in labels.items()},
        "rejected_owners": dict(rejected),
        "profile": profile,
    }, staged


def _normalization_inputs(parameters: Path, adapter: Path, java_home: Path, database: Path) -> dict:
    paths = {
        "parameters": parameters,
        "adapter": adapter,
        "database": database,
        "producer": Path(__file__),
        "peptide_inputs_producer": Path(peptide_inputs.__file__),
        "assignment_files_producer": Path(assignment_files.__file__),
        "file_relations_producer": Path(relations.__file__),
        "java": java_home / "bin/java",
    }
    return {name: peptide_inputs.file_identity(path) for name, path in paths.items()}


def normalize_native_outputs(  # noqa: PLR0913
    parameters: Path,
    adapter: Path,
    java_home: Path,
    workdir: Path,
    *,
    raw_files: list[Path],
    temporary_root: Path | None = None,
    inventory_workers: int = 1,
    inventory_heap_gb: int = 8,
    inventory_native_threads: int = 1,
) -> dict:
    """Correct source ownership before MSBooster or target/decoy rescoring.

    Parameters
    ----------
    parameters, adapter, java_home, workdir : pathlib.Path
        Executed native parameters, pinned adapter, JDK and private raw-output
        workspace. Original or previously rescored workspaces must not be passed.
    raw_files : list of pathlib.Path
        Complete acquisition population in manifest order. Acquisition contents
        are not read here; their basenames select the private native outputs.
    temporary_root : pathlib.Path or None, optional
        Existing private scratch directory for bounded inventory exports and the
        private typed ownership relations. The offered-form proof remains in ``workdir``.
    inventory_workers, inventory_heap_gb, inventory_native_threads : int, optional
        Concurrent inventory chunks and acquisitions, JVM heap GiB per chunk,
        and native threads per JVM. The two parallel phases run separately.
        Allocation fit is checked separately before submission; this
        entry point additionally enforces its effective CPU affinity.

    Returns
    -------
    dict
        Bound assignment certificate proving complete row coverage, unchanged
        native scores and offered chemical-form ownership. No rows are dropped.
    """
    parameters, adapter, java_home, workdir = (path.resolve() for path in (parameters, adapter, java_home, workdir))
    certificate = workdir / "NATIVE_ASSIGNMENTS.json"
    if certificate.exists():
        return _read_assignment_certificate(certificate, parameters, adapter, raw_files)
    if (workdir / "COMPLETE.json").exists() or list(workdir.rglob("*_edited.pin")):
        raise ValueError("Native ownership must be corrected in a new workspace before rescoring")
    files, fields = _outputs(workdir, raw_files), _settings(parameters)
    runtime = _inventory_resources(
        _InventoryRuntime(adapter, java_home, fields, inventory_workers, inventory_heap_gb, inventory_native_threads)
    )
    database = Path(fields["database_name"]).resolve(strict=True)
    started = _phase_start()
    inputs = _normalization_inputs(parameters, adapter, java_home, database)
    input_profile = _phase_profile(started)
    scratch = os.environ.get("TMPDIR") if temporary_root is None else temporary_root
    with TemporaryDirectory(prefix="dda-assignments-", dir=scratch) as temporary:
        population, staged = _normalize_population(files, database, workdir, runtime, Path(temporary))
        population["profile"]["inputs"] = input_profile
        started = _phase_start()
        _publish_native_outputs(inputs, population["files"], files, staged)
        population["profile"]["publication"] = _phase_profile(started)
    result: dict = {
        "schema": "dda_native_assignments/v1",
        "status": "complete",
        "rows_dropped": 0,
        "inputs": inputs,
    } | population
    for identity in inputs.values():
        peptide_inputs.validate_file_identity(identity, "native ownership before certificate completion")
    for record in result["files"]:
        for name in ("pin", "pepxml"):
            peptide_inputs.validate_file_identity(
                record[name]["output"], "corrected native output before certificate completion"
            )
    peptide_inputs.validate_file_identity(
        result["inventory"]["offered_forms"], "offered native inventory before completion"
    )
    relations.atomic_complete(certificate, result, exclusive=True)
    return result


@app.command()
def main(  # noqa: PLR0913
    parameters: Annotated[Path, typer.Option()],
    adapter: Annotated[Path, typer.Option()],
    java_home: Annotated[Path, typer.Option()],
    workdir: Annotated[Path, typer.Option()],
    raw: Annotated[list[Path], typer.Option()],
    inventory_workers: Annotated[int, typer.Option(min=1)] = 1,
    inventory_heap_gb: Annotated[int, typer.Option(min=1)] = 8,
    inventory_native_threads: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Validate and correct a complete private native output population."""
    logger.add(workdir / "native_assignments.log", mode="x")
    normalize_native_outputs(
        parameters,
        adapter,
        java_home,
        workdir,
        raw_files=raw,
        inventory_workers=inventory_workers,
        inventory_heap_gb=inventory_heap_gb,
        inventory_native_threads=inventory_native_threads,
    )


if __name__ == "__main__":
    app()
