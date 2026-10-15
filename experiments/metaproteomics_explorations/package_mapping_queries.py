"""Prepare package sequence/composition queries from immutable spectrum evidence."""

import hashlib
import math
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils import anchor_bag_matcher, mass_equivalent, peptides
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern, parse_pattern
from alphanovo.utils.mass_equivalent import (
    AA_MASS,
    CAM_MODIFICATION,
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as files
from outputs import anchor_figure_catalogue, anchor_mapping_inputs
from outputs import anchor_mapping_runner as runner

MODEL = "package_sequence_composition/v1"
POLICY = {
    "normalization": "normalize_peptide_sequence (I/L)",
    "aggregation": "all-mode, all-observation union; no exact-first suppression",
    "unmodified_swap_depth": 1,
    "bag_expand_mass_equivalents": False,
    "modified_variants": "generate_modified_mass_equivalent_variants for CAM-bearing forms; parallel union",
    "precursor_filter": False,
    "native_mass_interval_filter": False,
    "protein_hit_cap": None,
}
SOURCES = ("catalogue", "appended")
BATCH_SIZE = 8192
QUERY_BATCH_SIZE = 32768
RESIDUES = frozenset(AA_MASS)


class _Progress:
    def __init__(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("progress_seconds must be finite and positive")
        self.seconds = seconds
        self.last = time.monotonic()

    def emit(self, message: str, *args: object, stage: bool = False) -> None:
        now = time.monotonic()
        if stage or now - self.last >= self.seconds:
            logger.info(message, *args)
            self.last = now

    @contextmanager
    def blocking(self, description: str) -> Iterator[None]:
        stopped = Event()

        def heartbeat() -> None:
            while not stopped.wait(self.seconds):
                self.emit("Preparing package queries: {}", description)

        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()


class _Identities:
    def __init__(self) -> None:
        self.hashed = {}
        self.observed = {}
        self.physical = {}

    def checked(self, record: dict, *, digest: bool = True) -> Path:
        if not {"path", "size", "mtime_ns", "sha256"} <= record.keys():
            raise ValueError("Incomplete bound file identity")
        path = Path(record["path"]).resolve()
        key = str(path)
        before = self._physical_state(path)
        if key in self.observed and self.observed[key] != record:
            raise ValueError(f"Conflicting frozen identities for {path}")
        if key in self.physical and self.physical[key] != before:
            raise ValueError(f"Frozen file changed after validation: {path}")
        runner.check_identity({**record, "path": key})
        if digest and self.hashed.get(key) != record:
            runner.check_identity({**record, "path": key}, digest=True)
        after = self._physical_state(path)
        if before != after:
            raise ValueError(f"Frozen file changed during validation: {path}")
        self.observed[key] = dict(record)
        self.physical[key] = after
        if digest:
            self.hashed[key] = dict(record)
        return path

    def remember(self, record: dict) -> None:
        key = str(self.checked(record, digest=False))
        self.hashed[key] = dict(record)

    @staticmethod
    def _physical_state(path: Path) -> tuple[int, int, int, int, int]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def unchanged(self) -> None:
        for key, record in self.observed.items():
            if self._physical_state(Path(record["path"])) != self.physical[key]:
                raise ValueError(f"Frozen file changed after validation: {record['path']}")
            runner.check_identity(record)


EVIDENCE_SCHEMA = pa.schema(
    [
        ("file_id", pa.int64()),
        ("path", pa.string()),
        ("sha256", pa.string()),
        ("size", pa.int64()),
        ("mtime_ns", pa.int64()),
    ]
)
FORM_SCHEMA = pa.schema(
    [
        ("form_id", pa.int64()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("modified", pa.string()),
    ]
)
QUERY_SCHEMA = pa.schema(
    [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.bool_())]
)
OWNER_SCHEMA = pa.schema(
    [
        ("owner_id", pa.int64()),
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("form_id", pa.int64()),
        ("bag_query_id", pa.int64()),
        ("bag_status", pa.string()),
        ("evidence_file_id", pa.int64()),
        ("evidence_row", pa.int64()),
    ]
)
NORM_QUERY_SCHEMA = pa.schema([("norm", pa.string()), ("query_id", pa.int64()), ("mode", pa.string())])
FORM_QUERY_SCHEMA = pa.schema([("form_id", pa.int64()), ("query_id", pa.int64())])
RAW_SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("bag", pa.string()),
        ("bag_status", pa.string()),
        ("evidence_file_id", pa.int64()),
        ("evidence_row", pa.int64()),
    ]
)
GRAPH_SCHEMAS = {
    "evidence_files": EVIDENCE_SCHEMA,
    "forms": FORM_SCHEMA,
    "queries": QUERY_SCHEMA,
    "owners": OWNER_SCHEMA,
    "norm_queries": NORM_QUERY_SCHEMA,
    "form_queries": FORM_QUERY_SCHEMA,
}


def relation(path: Path, keys: tuple[str, ...]) -> files.Relation:
    with pq.ParquetFile(path) as parquet:
        return files.Relation((path,), parquet.schema_arrow, keys, parquet.metadata.num_rows)


def project(path: Path, output: Path, columns: dict[str, str]) -> Path:
    """Project and explicitly rename columns while retaining their Arrow types."""
    schema = pq.read_schema(path)
    projected = pa.schema(
        [pa.field(new, schema.field(old).type, nullable=schema.field(old).nullable) for old, new in columns.items()]
    )
    files.write_batches(
        output,
        projected,
        (
            pa.Table.from_batches([batch]).rename_columns(list(columns.values()))
            for batch in files.scan_batches(path, columns=list(columns))
        ),
    )
    return output


def _numbered(path: Path, output: Path, schema: pa.Schema, name: str) -> None:
    def batches() -> Iterator[pa.RecordBatch | pa.Table]:
        offset = 1
        for batch in files.scan_batches(path):
            table = pa.Table.from_batches([batch])
            table = table.add_column(0, name, pa.array(np.arange(offset, offset + len(table), dtype=np.int64)))
            offset += len(table)
            yield table.select(schema.names).cast(schema)

    files.write_batches(output, schema, batches())


class GraphBuilder:
    """Build an immutable package ownership graph from bounded evidence batches."""

    def __init__(self, output: Path, *, memory_gb: int = 1) -> None:
        if memory_gb < 1:
            raise ValueError("memory_gb must be positive")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.memory_bytes = memory_gb * 1024**3
        self.temporary = TemporaryDirectory(prefix="package-graph-")
        self.work = Path(self.temporary.name)
        self.records = []
        self.writer = pq.ParquetWriter(self.work / ".owners.raw.parquet", RAW_SCHEMA, compression="zstd")
        self.finished = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.writer.close()
        self.temporary.cleanup()

    def add_file(self, record: dict) -> int:
        if any(old["path"] == record["path"] for old in self.records):
            raise ValueError("An evidence file is bound more than once")
        self.records.append(record)
        return len(self.records)

    def ingest(self, file_id: int, rows: Iterable[tuple[int, dict]], alphabet: Alphabet) -> None:
        if not 1 <= file_id <= len(self.records):
            raise ValueError("Unknown evidence file ID")
        staged = []
        for index, row in rows:
            if type(index) is not int or index < 0:
                raise ValueError("Invalid absolute evidence row")
            sequence, norm = row["sequence"], row["norm"]
            if (
                not isinstance(sequence, str)
                or not sequence
                or set(sequence) - RESIDUES
                or normalize_peptide_sequence(sequence) != norm
            ):
                raise ValueError("Invalid or inconsistently normalized evidence sequence")
            _modified_sequence(alphabet, sequence, row["mods"], row["mod_sites"])
            bag, status = _bag_query(row["pattern"], norm)
            if row["source"] not in SOURCES or not row["sample"] or not row["spectrum"]:
                raise ValueError("Invalid owner source/sample/spectrum")
            staged.append(
                {
                    **{
                        name: row[name]
                        for name in ("sample", "source", "spectrum", "norm", "sequence", "mods", "mod_sites")
                    },
                    "bag": bag,
                    "bag_status": status,
                    "evidence_file_id": file_id,
                    "evidence_row": index,
                }
            )
            if len(staged) >= BATCH_SIZE:
                self.writer.write_table(pa.Table.from_pylist(staged, schema=RAW_SCHEMA))
                staged.clear()
        if staged:
            self.writer.write_table(pa.Table.from_pylist(staged, schema=RAW_SCHEMA))

    def sort(self, path: Path, name: str, keys: tuple[str, ...], *, unique: bool = False) -> Path:
        output = self.work / name
        files.external_sort(path, output, keys, memory_bytes=self.memory_bytes, unique=unique)
        return output

    def finish(self, progress: _Progress) -> dict:
        if self.finished:
            raise ValueError("Ownership graph already finalized")
        self.writer.close()
        self.finished = True
        files.write_rows(
            self.work / "evidence_files.parquet",
            EVIDENCE_SCHEMA,
            ({"file_id": index, **record} for index, record in enumerate(self.records, start=1)),
        )
        raw = self.sort(self.work / ".owners.raw.parquet", ".owners.ordered.parquet", ("sample", "spectrum"))
        previous = None
        for row in files.scan_rows(raw, columns=["sample", "spectrum"]):
            key = row["sample"], row["spectrum"]
            if key == previous:
                raise ValueError("Duplicate spectrum owner")
            previous = key
        evidence = project(
            raw,
            self.work / ".evidence.keys.parquet",
            {"evidence_file_id": "evidence_file_id", "evidence_row": "evidence_row"},
        )
        evidence = self.sort(evidence, ".evidence.unique.parquet", ("evidence_file_id", "evidence_row"), unique=True)
        if relation(evidence, ()).rows != relation(raw, ()).rows:
            raise ValueError("An absolute evidence row is owned more than once")
        owner_schema = pa.schema([("owner_id", pa.int64()), *RAW_SCHEMA])
        _numbered(raw, self.work / ".owners.numbered.parquet", owner_schema, "owner_id")
        form_values = project(
            raw, self.work / ".forms.values.parquet", {name: name for name in ("norm", "sequence", "mods", "mod_sites")}
        )
        form_values = self.sort(form_values, ".forms.distinct.parquet", ("sequence", "mods", "mod_sites"), unique=True)
        alphabet = Alphabet()
        form_schema = pa.schema(list(FORM_SCHEMA)[1:])
        files.write_rows(
            self.work / ".forms.modified.parquet",
            form_schema,
            (
                {**row, "modified": _modified_sequence(alphabet, row["sequence"], row["mods"], row["mod_sites"])}
                for row in files.scan_rows(form_values)
            ),
        )
        _numbered(self.work / ".forms.modified.parquet", self.work / "forms.parquet", FORM_SCHEMA, "form_id")
        _generate_queries(self, progress)
        _resolve_owners(self)
        population = _owner_population(self.work, self.memory_bytes)
        counts = Counter()
        for batch in files.scan_batches(self.work / "queries.parquet"):
            for kind in ("sequence", "bag"):
                counts[kind] += pc.sum(pc.cast(pc.equal(batch.column("kind"), kind), pa.int64())).as_py() or 0
            counts["searchable"] += pc.sum(pc.cast(batch.column("searchable"), pa.int64())).as_py() or 0
            counts["total"] += len(batch)
        counts["unsearchable"] = counts["total"] - counts["searchable"]
        for path in self.work.glob(".*.parquet"):
            path.unlink()
        for name in GRAPH_SCHEMAS:
            shutil.copyfile(self.work / f"{name}.parquet", self.output / f"{name}.parquet")
        return {
            "files": {f"{name}.parquet": runner.identity(self.output / f"{name}.parquet") for name in GRAPH_SCHEMAS},
            "query_counts": {name: counts[name] for name in ("sequence", "bag", "searchable", "unsearchable", "total")},
            "forms": relation(self.work / "forms.parquet", ()).rows,
            "population": population,
        }


def _modified_sequence(alphabet: Alphabet, sequence: str, mods: str, mod_sites: str) -> str:
    if not isinstance(sequence, str) or not sequence or set(sequence) - RESIDUES:
        raise ValueError("Invalid evidence sequence")
    if not isinstance(mods, str) or not isinstance(mod_sites, str):
        raise TypeError("Modification fields must be nonnull strings")
    names = mods.split(";") if mods else []
    sites = [int(site) for site in mod_sites.split(";")] if mod_sites else []
    if len(names) != len(sites) or len(set(sites)) != len(sites):
        raise ValueError("Modification/site count mismatch or duplicate localization")
    for name, site in zip(names, sites, strict=True):
        if name in (CAM_MODIFICATION, "Oxidation@M"):
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == name.rsplit("@", 1)[1]
        else:
            valid = name == "Acetyl@Any_N-term" and site == 0
        if not valid:
            raise ValueError(f"Unsupported evidence modification/localization: {name}@{site}")
    if not names:
        return sequence
    return "".join(alphabet.apply_modifications(sequence, mods, mod_sites))


def _bag_query(pattern: str, norm: str) -> tuple[str | None, str]:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Empty bag pattern in complete evidence")
    elements = parse_pattern(pattern, normalizer=normalize_peptide_sequence)
    parts = []
    cursor = 0
    contains_bag = False
    for element in elements:
        if isinstance(element, str):
            if not element or set(element) - RESIDUES or norm[cursor : cursor + len(element)] != element:
                raise ValueError("Bag anchor does not preserve its evidence sequence")
            cursor += len(element)
            parts.append(element)
        else:
            length = sum(element.values())
            if not length or set(element) - RESIDUES or Counter(norm[cursor : cursor + length]) != element:
                raise ValueError("Bag composition does not preserve its evidence sequence")
            cursor += length
            parts.append("[" + "".join(sorted(element.elements())) + "]")
            contains_bag = True
    if cursor != len(norm):
        raise ValueError("Bag pattern does not cover its complete evidence sequence")
    canonical = "".join(parts)
    if not contains_bag:
        return None, "not_applicable"
    return canonical, "searchable" if is_searchable_pattern(canonical) else "unsearchable"


def _generate_queries(graph: GraphBuilder, progress: _Progress) -> None:  # noqa: C901 -- explicit bounded scientific stages
    root = graph.work
    norm_path = project(root / "forms.parquet", root / ".norm.values.parquet", {"norm": "norm"})
    norms = graph.sort(norm_path, ".norm.distinct.parquet", ("norm",), unique=True)
    swaps = build_swap_table()
    norm_schema = pa.schema(
        [("norm", pa.string()), ("kind", pa.string()), ("value", pa.string()), ("mode", pa.string())]
    )

    def norm_rows() -> Iterator[dict]:
        for index, row in enumerate(files.scan_rows(norms), start=1):
            norm = row["norm"]
            yield {"norm": norm, "kind": "sequence", "value": norm, "mode": "exact"}
            for value in sorted(generate_variants(norm, swaps)):
                yield {"norm": norm, "kind": "sequence", "value": value, "mode": "mass_swap"}
            progress.emit("Generated variants for {:,} normalized peptides", index)

    files.write_rows(root / ".norm.links.parquet", norm_schema, norm_rows(), batch_size=QUERY_BATCH_SIZE)
    form_schema = pa.schema([("form_id", pa.int64()), ("kind", pa.string()), ("value", pa.string())])

    def form_rows() -> Iterator[dict]:
        for row in files.scan_rows(root / "forms.parquet"):
            if CAM_MODIFICATION in row["mods"]:
                variants = sorted(generate_modified_mass_equivalent_variants(row["modified"]))
                if not variants:
                    raise ValueError("CAM-bearing peptidoform has no modified variants")
                for value in variants:
                    yield {"form_id": row["form_id"], "kind": "sequence", "value": normalize_peptide_sequence(value)}

    files.write_rows(root / ".form.links.parquet", form_schema, form_rows(), batch_size=QUERY_BATCH_SIZE)
    values_schema = pa.schema(list(QUERY_SCHEMA)[1:])

    def values() -> Iterator[pa.RecordBatch | pa.Table]:
        for path in (root / ".norm.links.parquet", root / ".form.links.parquet"):
            for batch in files.scan_batches(path, columns=["kind", "value"]):
                table = pa.Table.from_batches([batch]).append_column(
                    "searchable", pa.array(np.ones(len(batch), dtype=bool))
                )
                yield table
        for batch in files.scan_batches(root / ".owners.raw.parquet", columns=["bag", "bag_status"]):
            table = pa.Table.from_batches([batch])
            mask = pc.is_valid(table["bag"])
            table = table.filter(mask)
            yield pa.table(
                {
                    "kind": pa.repeat("bag", len(table)),
                    "value": table["bag"],
                    "searchable": pc.equal(table["bag_status"], "searchable"),
                },
                schema=values_schema,
            )

    files.sort_relation(
        values(),
        values_schema,
        ("kind", "value"),
        root / ".queries.distinct.parquet",
        memory_bytes=graph.memory_bytes,
        unique=True,
    )
    _numbered(root / ".queries.distinct.parquet", root / "queries.parquet", QUERY_SCHEMA, "query_id")
    query_keys = project(
        root / "queries.parquet",
        root / ".query.keys.parquet",
        {"kind": "query_kind", "value": "query_value", "query_id": "query_id"},
    )
    for name, schema in (("norm", NORM_QUERY_SCHEMA), ("form", FORM_QUERY_SCHEMA)):
        links = graph.sort(root / f".{name}.links.parquet", f".{name}.links.ordered.parquet", ("kind", "value"))
        joined = files.merge_join(
            relation(links, ("kind", "value")),
            relation(query_keys, ("query_kind", "query_value")),
            ("kind", "value"),
            ("query_kind", "query_value"),
            schema,
            memory_bytes=graph.memory_bytes,
        )
        keys = tuple(schema.names)
        files.sort_relation(
            joined, schema, keys, root / f"{name}_queries.parquet", memory_bytes=graph.memory_bytes, unique=True
        )


def _resolve_owners(graph: GraphBuilder) -> None:
    root = graph.work
    owners = graph.sort(
        root / ".owners.numbered.parquet", ".owners.form.ordered.parquet", ("sequence", "mods", "mod_sites")
    )
    forms = project(
        root / "forms.parquet",
        root / ".form.keys.parquet",
        {"sequence": "form_sequence", "mods": "form_mods", "mod_sites": "form_sites", "form_id": "form_id"},
    )
    schema = pa.schema([*pq.read_schema(owners), ("form_id", pa.int64())])
    files.write_batches(
        root / ".owners.forms.parquet",
        schema,
        files.merge_join(
            relation(owners, ("sequence", "mods", "mod_sites")),
            relation(forms, ("form_sequence", "form_mods", "form_sites")),
            ("sequence", "mods", "mod_sites"),
            ("form_sequence", "form_mods", "form_sites"),
            schema,
            memory_bytes=graph.memory_bytes,
        ),
    )
    owners = graph.sort(root / ".owners.forms.parquet", ".owners.bag.ordered.parquet", ("bag",))
    bags_schema = pa.schema([("query_bag", pa.string()), ("bag_query_id", pa.int64())])

    def bags() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in files.scan_batches(root / "queries.parquet"):
            table = pa.Table.from_batches([batch]).filter(pc.equal(batch.column("kind"), "bag"))
            yield table.select(["value", "query_id"]).rename_columns(bags_schema.names)

    files.write_batches(root / ".bag.keys.parquet", bags_schema, bags())
    joined = files.merge_join(
        relation(owners, ("bag",)),
        relation(root / ".bag.keys.parquet", ("query_bag",)),
        ("bag",),
        ("query_bag",),
        OWNER_SCHEMA,
        how="left",
        memory_bytes=graph.memory_bytes,
    )
    files.sort_relation(joined, OWNER_SCHEMA, ("owner_id",), root / "owners.parquet", memory_bytes=graph.memory_bytes)


def _check_preparation(record: dict) -> None:
    if (
        record.get("schema") != "anchor_mapping_preparation/v2"
        or record.get("scientific_model") != runner.MODEL
        or record.get("complete") is not True
        or record.get("population_complete") is not True
        or record.get("missing_runs") != []
        or record.get("missing_population_memberships") != 0
    ):
        raise ValueError("AN+ requires a complete unsampled native evidence preparation")
    if record.get("population") is None:
        raise ValueError("AN+ preparation does not describe the complete accepted cohort")
    if not record.get("evidence"):
        raise ValueError("Preparation has no bound per-run evidence")
    if (
        sum(item["counts"][source]["accepted"] for item in record["evidence"] for source in SOURCES)
        != record["population"]["accepted_psms"]
    ):
        raise ValueError("Prepared evidence owner total differs from the complete AN+ population")
    if sum(counts["accepted"] for item in record["evidence"] for counts in item["counts"].values()) != record["owners"]:
        raise ValueError("Native preparation owner total disagrees with its evidence files")
    for source in SOURCES:
        total = sum(item["counts"][source]["accepted"] for item in record["evidence"])
        if total != record["population"][f"{source}_psms"]:
            raise ValueError(f"Prepared {source} owner count differs from the complete AN+ population")


def _assigned_sources(row: dict) -> tuple[str, ...]:
    if any(type(row[source]) is not bool for source in SOURCES):
        raise ValueError("Census assignment must be a nonnull boolean")
    sources = tuple(source for source in SOURCES if row[source])
    if not sources:
        raise ValueError("Unassigned peptide in the AN+ census")
    return sources


def _load_population(  # noqa: C901, PLR0913 -- explicit bounded scientific stages
    output: Path, preparation: dict, inputs: dict, runs: set[str], identities: _Identities, memory_bytes: int
) -> Path:
    if preparation["population_census"] != inputs["evidence"]:
        raise ValueError("Prepared census differs from the bound input manifest")
    schema = pa.schema([("sample", pa.string()), ("source", pa.string()), ("norm", pa.string())])

    def memberships() -> Iterator[dict]:
        for batch in files.scan_batches(identities.checked(inputs["evidence"]), columns=["sample", "norm", *SOURCES]):
            for row in batch.to_pylist():
                if (
                    row["sample"] not in runs
                    or not row["norm"]
                    or normalize_peptide_sequence(row["norm"]) != row["norm"]
                ):
                    raise ValueError("Invalid frozen census membership")
                for source in _assigned_sources(row):
                    yield {"sample": row["sample"], "source": source, "norm": row["norm"]}

    files.write_rows(output / ".census.raw.parquet", schema, memberships())
    files.external_sort(
        output / ".census.raw.parquet",
        output / ".census.parquet",
        tuple(schema.names),
        memory_bytes=memory_bytes,
        unique=True,
    )
    expected_schema = pa.schema([("norm", pa.string()), ("source", pa.string())])

    def queries() -> Iterator[dict]:
        for batch in files.scan_batches(identities.checked(inputs["queries"]), columns=["norm", *SOURCES]):
            for row in batch.to_pylist():
                for source in _assigned_sources(row):
                    yield {"norm": row["norm"], "source": source}

    files.write_rows(output / ".census.queries.raw.parquet", expected_schema, queries())
    files.external_sort(
        output / ".census.queries.raw.parquet",
        output / ".census.queries.parquet",
        tuple(expected_schema.names),
        memory_bytes=memory_bytes,
        unique=True,
    )
    project(output / ".census.parquet", output / ".census.norms.raw.parquet", {"norm": "norm", "source": "source"})
    files.external_sort(
        output / ".census.norms.raw.parquet",
        output / ".census.norms.parquet",
        tuple(expected_schema.names),
        memory_bytes=memory_bytes,
        unique=True,
    )
    _same_rows(
        output / ".census.norms.parquet",
        output / ".census.queries.parquet",
        "Prepared run census differs from the frozen peptide census",
    )
    return output / ".census.parquet"


def _same_rows(first: Path, second: Path, message: str) -> None:
    if any(left != right for left, right in zip_longest(files.scan_rows(first), files.scan_rows(second))):
        raise ValueError(message)


def _validate_source_metadata(source: str, sidecar: dict, inputs: dict, identities: _Identities) -> None:
    run = sidecar["sample"]
    search = anchor_mapping_inputs.SEARCH_ARM
    frozen = inputs["searches"][search][run]
    actual = sidecar["source_identities"][source]
    expected = {
        "arm": search,
        "psm": frozen["outputs"]["psm"],
        "mzml": frozen["source_identity"]["files"]["mzml"],
        "completion_input_digest": frozen["input_digest"],
        "completion_producer_digest": frozen["producer_digest"],
    }
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Evidence source is outside the frozen search scope: {run}/{source}")
    counts = sidecar["counts"][source]
    accepted = inputs["accepted_counts"][search][run][source]
    if (
        any(type(counts[key]) is not int or counts[key] < 0 for key in ("accepted", "emitted", "missing", "sampled"))
        or counts["accepted"] != accepted
        or counts["emitted"] != accepted
        or counts["missing"]
        or counts["sampled"]
        or counts["normalized_membership_sha256"] != counts["emitted_normalized_membership_sha256"]
        or counts["unique_normalized_peptides"] != counts["emitted_unique_normalized_peptides"]
    ):
        raise ValueError(f"Incomplete evidence population: {run}/{source}")
    member = inputs["run_memberships"][run][source]
    if any(counts[key] != member[key] for key in ("normalized_membership_sha256", "unique_normalized_peptides")):
        raise ValueError("Evidence membership differs from the AN+ census")
    for name in ("psm", "mzml", "workflow", "fragger_params"):
        identities.checked(actual[name], digest=False)


def _validate_sidecar(  # noqa: PLR0913
    entry: dict, sidecar: dict, preparation: dict, inputs: dict, runs: set[str], identities: _Identities
) -> str:
    run = sidecar["sample"]
    if (
        sidecar.get("schema") != "anchor_mapping_evidence/v2"
        or sidecar.get("scientific_model") != runner.MODEL
        or run not in runs
        or set(sidecar.get("cohort_runs", ())) != runs
        or sidecar.get("manifest") != preparation["input_manifest"]
        or sidecar.get("complete") is not True
        or sidecar.get("sampled") is not False
        or entry.get("complete") is not True
        or entry.get("sampled") is not False
        or sidecar.get("sampling", {}).get("max_psms_per_run") != 0
    ):
        raise ValueError(f"Incomplete or differently bound evidence sidecar: {run}")
    if sidecar.get("population") != preparation["population"]:
        raise ValueError("Evidence sidecar population is not the complete AN+ cohort")
    runner.validate_profile(sidecar["profile"], runner.mass_profile())
    for field in ("counts", "source_identities", "profile"):
        if sidecar[field] != entry[field]:
            raise ValueError(f"Evidence sidecar differs from preparation: {run}/{field}")
    if set(sidecar["counts"]) != set(SOURCES) or set(sidecar["source_identities"]) != set(SOURCES):
        raise ValueError("Evidence source scope differs from its cohort")
    for source in SOURCES:
        _validate_source_metadata(source, sidecar, inputs, identities)
    for key in ("path", "size", "sha256"):
        if sidecar["output"][key] != entry["evidence"][key]:
            raise ValueError("Parquet output differs from its frozen sidecar")
    return run


def _owner_population(output: Path, memory_bytes: int) -> dict:
    owner_path = output / "owners.parquet"
    totals = Counter()
    for batch in files.scan_batches(owner_path, columns=["source"]):
        for source in SOURCES:
            totals[source] += pc.sum(pc.cast(pc.equal(batch.column("source"), source), pa.int64())).as_py() or 0
    project(owner_path, output / ".population.values.parquet", {"source": "source", "norm": "norm"})
    files.external_sort(
        output / ".population.values.parquet",
        output / ".population.distinct.parquet",
        ("source", "norm"),
        memory_bytes=memory_bytes,
        unique=True,
    )
    distinct = Counter()
    for batch in files.scan_batches(output / ".population.distinct.parquet", columns=["source"]):
        for source in SOURCES:
            distinct[source] += pc.sum(pc.cast(pc.equal(batch.column("source"), source), pa.int64())).as_py() or 0
    project(owner_path, output / ".population.norm.values.parquet", {"norm": "norm"})
    files.external_sort(
        output / ".population.norm.values.parquet",
        output / ".population.norm.distinct.parquet",
        ("norm",),
        memory_bytes=memory_bytes,
        unique=True,
    )
    return {
        "owners": relation(owner_path, ()).rows,
        "norms": relation(output / ".population.norm.distinct.parquet", ()).rows,
        "sources": {source: {"owners": totals[source], "norms": distinct[source]} for source in SOURCES},
        "population_coverage_complete": True,
    }


def _validate_graph_population(  # noqa: PLR0913 -- explicit bounded scientific stages
    output: Path, preparation: dict, census: Path, source_counts: dict, population: dict, memory_bytes: int
) -> None:
    project(
        output / "owners.parquet",
        output / ".observed.census.values.parquet",
        {"sample": "sample", "source": "source", "norm": "norm"},
    )
    files.external_sort(
        output / ".observed.census.values.parquet",
        output / ".observed.census.parquet",
        ("sample", "source", "norm"),
        memory_bytes=memory_bytes,
        unique=True,
    )
    _same_rows(output / ".observed.census.parquet", census, "Owners do not exactly cover the accepted census")
    previous = None
    digest = hashlib.sha256()
    count = 0

    def check(key: tuple[str, str]) -> None:
        expected = source_counts[key]
        if (
            digest.hexdigest() != expected["normalized_membership_sha256"]
            or count != expected["unique_normalized_peptides"]
        ):
            raise ValueError(f"Retained evidence peptide membership mismatch: {key}")

    for row in files.scan_rows(output / ".observed.census.parquet"):
        key = row["sample"], row["source"]
        if previous is not None and key != previous:
            check(previous)
            digest, count = hashlib.sha256(), 0
        digest.update((row["norm"] + "\n").encode())
        count += 1
        previous = key
    if previous is not None:
        check(previous)
    expected = preparation["population"]
    if population["owners"] != expected["accepted_psms"] or population["norms"] != expected["peptide_count"]:
        raise ValueError("Owner/peptide coverage differs from the accepted population")
    for source in SOURCES:
        if population["sources"][source]["owners"] != expected[f"{source}_psms"]:
            raise ValueError("Owner source coverage differs from the accepted population")


def _ingest_evidence(  # noqa: C901, PLR0913 -- explicit bounded scientific stages
    graph: GraphBuilder,
    preparation: dict,
    inputs: dict,
    runs: set[str],
    identities: _Identities,
    alphabet: Alphabet,
    progress: _Progress,
) -> dict:
    seen_runs, source_counts = set(), {}
    for entry in preparation["evidence"]:
        sidecar = runner.read_json(identities.checked(entry["sidecar"]))
        run = _validate_sidecar(entry, sidecar, preparation, inputs, runs, identities)
        if run in seen_runs:
            raise ValueError(f"Duplicate prepared evidence run: {run}")
        seen_runs.add(run)
        path = identities.checked(entry["evidence"])
        file_id = graph.add_file(entry["evidence"])
        parquet = pq.ParquetFile(path)
        for field, expected in runner.EVIDENCE_FIELDS.items():
            if field not in parquet.schema_arrow.names or not runner.compatible_type(
                parquet.schema_arrow.field(field).type, expected
            ):
                raise ValueError(f"Invalid evidence column type: {path}/{field}")
        emitted, offset = Counter(), 0
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=list(runner.EVIDENCE_FIELDS)):
            accepted = []
            for index, row in enumerate(batch.to_pylist()):
                runner.validate_evidence_row(row, run, sidecar["profile"])
                if (
                    row["sample"] != run
                    or row["source"] not in SOURCES
                    or row["search_arm"] != anchor_mapping_inputs.SEARCH_ARM
                ):
                    raise ValueError("Evidence row scope differs from its sidecar")
                emitted[row["source"]] += 1
                accepted.append((offset + index, row))
            graph.ingest(file_id, accepted, alphabet)
            offset += len(batch)
            progress.emit("Ingesting {} row {:,}", run, offset)
        if offset != parquet.metadata.num_rows:
            raise ValueError("Evidence Parquet was not completely consumed")
        for source, counts in sidecar["counts"].items():
            if emitted[source] != counts["emitted"]:
                raise ValueError(f"Evidence consumption count mismatch: {run}/{source}")
            source_counts[run, source] = counts
    if seen_runs != runs:
        raise ValueError("Evidence does not cover every frozen sample")
    return source_counts


def prepare(anplus_preparation: Path, original_root: Path, output: Path, progress_seconds: float = 60.0) -> dict:
    """Prepare all catalogue and appended owners of the complete augmented AN+ search.

    Parameters
    ----------
    anplus_preparation : pathlib.Path
        Completed native AN+ preparation JSON binding all per-run evidence.
    original_root : pathlib.Path
        Immutable original cohort root containing the canonical search catalogue.
    output : pathlib.Path
        Fresh or empty directory for typed graph files and ``PREPARATION.json``.
    progress_seconds : float, default=60.0
        Minimum interval between progress messages, apart from completed stages.

    Returns
    -------
    dict
        Complete provenance manifest, also published last as ``PREPARATION.json``.

    Raises
    ------
    ValueError
        If provenance, ownership, chemistry, census coverage or output safety fails.
    """
    started, cpu_started = time.perf_counter(), time.process_time()
    progress = _Progress(progress_seconds)
    output, original_root = Path(output).resolve(), Path(original_root).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Preparation requires a fresh or empty output directory; partial outputs cannot be reused")
    identities = _Identities()
    producers = {
        "queries": runner.identity(__file__),
        "file_relations": runner.identity(files.__file__),
        "mass_equivalent": runner.identity(mass_equivalent.__file__),
        "anchor_bag_matcher": runner.identity(anchor_bag_matcher.__file__),
        "peptides": runner.identity(peptides.__file__),
        "alphabet": runner.identity(Path(__file__).resolve().parents[2] / "alphanovo/tokenizers/tokenizers.py"),
        "native_catalogue": runner.identity(anchor_figure_catalogue.__file__),
        "native_runner": runner.identity(runner.__file__),
    }
    for record in producers.values():
        identities.remember(record)
    input_preparation = runner.identity(anplus_preparation)
    identities.remember(input_preparation)
    plus = runner.read_json(anplus_preparation)
    _check_preparation(plus)
    # The immutable helper proves that these human/cRAP components reconstruct
    # the original canonical search catalogue; no baseline evidence is mapped.
    with progress.blocking("binding original catalogue components"):
        catalogue = anchor_figure_catalogue._bound_catalogue(original_root, plus)
    for record in (catalogue["cohort_input_manifest"], catalogue["original_input_manifest"], *catalogue["components"]):
        identities.remember(record)
    inputs = runner.read_json(identities.checked(plus["input_manifest"]))
    samples = inputs["analysis_identity"]["cohort"]["samples"]
    runs = set(samples)
    if (
        not runs
        or len(runs) != len(samples)
        or set(inputs["run_memberships"]) != runs
        or set(inputs["searches"]["uhgp90"]) != runs
    ):
        raise ValueError("Input manifest does not declare the complete AN+ cohort")
    identities.checked(inputs["input_contract"])
    references = {**plus["references"], "human": catalogue["components"][1], "crap": catalogue["components"][2]}
    for record in references.values():
        identities.checked(record, digest=False)
    for record in plus["auxiliary_taxonomy"].values():
        identities.checked(record)
    progress.emit("Validated complete AN+ preparation and original catalogue", stage=True)
    output.mkdir(parents=True, exist_ok=True)
    with GraphBuilder(output) as graph:
        alphabet = Alphabet()
        with progress.blocking("checking frozen census and ingesting complete evidence"):
            source_counts = _ingest_evidence(graph, plus, inputs, runs, identities, alphabet, progress)
        with progress.blocking("generating and linking package query files"):
            graph_result = graph.finish(progress)
        with progress.blocking("validating exact accepted census coverage"):
            census = _load_population(graph.work, plus, inputs, runs, identities, graph.memory_bytes)
            _validate_graph_population(
                graph.work, plus, census, source_counts, graph_result["population"], graph.memory_bytes
            )
    for path in output.glob(".*.parquet"):
        path.unlink()
    identities.unchanged()
    population = graph_result["population"]
    query_counts = graph_result["query_counts"]
    form_count = graph_result["forms"]
    manifest = {
        "schema": "package_mapping_preparation/v1",
        "complete": True,
        "scientific_model": MODEL,
        "policy": POLICY,
        "files": graph_result["files"],
        "input_preparation": input_preparation,
        "cohort_input_manifest": plus["input_manifest"],
        "original_root": str(original_root),
        "references": references,
        "auxiliary_taxonomy": plus["auxiliary_taxonomy"],
        "catalogue_binding": catalogue,
        "population": population,
        "query_counts": query_counts,
        "forms": form_count,
        "producers": producers,
        "reference_identity_policy": "bound SHA256 and current size/mtime; full FASTA consumption belongs to scan",
        "evidence_identity_policy": "each complete Parquet SHA256 verified once; absolute zero-based row identities retained",
        "elapsed_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
    }
    runner.write_json(output / "PREPARATION.json", manifest)
    progress.emit(
        "Published complete preparation: {:,} owners, {:,} queries",
        population["owners"],
        query_counts["total"],
        stage=True,
    )
    return manifest
