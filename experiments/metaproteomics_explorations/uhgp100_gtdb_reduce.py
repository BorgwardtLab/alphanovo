"""Reduce a completed native UHGP-100 scan to spectrum-constrained GTDB LCA.

Taxonomic identities here are GTDB lineage labels, not NCBI TaxIDs. All compatible
protein hits are retained until after the owner-specific precursor-window join.
"""

import csv
import os
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import pattern_mass
from experiments.metaproteomics_explorations.pattern_mass import PatternMassIndex
from outputs import anchor_mapping_runner as runner

app = typer.Typer(no_args_is_help=True)
RANKS = (
    ("d", "domain"),
    ("p", "phylum"),
    ("c", "class"),
    ("o", "order"),
    ("f", "family"),
    ("g", "genus"),
    ("s", "species"),
)


def _same_identity(record: dict, path: Path, *, digest: bool = True) -> None:
    """Check recorded source identity, including the FASTA digest."""
    if set(record) != {"path", "size", "mtime_ns", "sha256"} or Path(record["path"]).resolve() != path.resolve():
        raise ValueError(f"Input identity does not describe {path}")
    runner.check_identity(record, digest=digest)


def _inputs(scan_path: Path, metadata_path: Path) -> tuple[dict, dict, dict, dict]:
    scan = runner.read_json(scan_path)
    if scan.get("schema") != "uhgp100_native_scan/v1" or scan.get("complete") is not True:
        raise ValueError("A completed full UHGP-100 native scan is required")
    if scan.get("scientific_model") != runner.MODEL:
        raise ValueError("Incompatible spectrum-constrained scientific model")
    shard_count = scan.get("shard_count")
    if type(shard_count) is not int or shard_count < 1 or type(scan.get("threads")) is not int or scan["threads"] < 1:
        raise ValueError("Invalid scan shard count or thread count")
    preparation_path = Path(scan["preparation"]["path"])
    _same_identity(scan["preparation"], preparation_path)
    preparation_dir = preparation_path.parent
    preparation = runner.checked_preparation(preparation_dir)
    if not preparation.get("population_complete") or preparation.get("missing_population_memberships"):
        raise ValueError("The frozen AN+ preparation does not cover the full cohort")
    for field, filename in (("query", "queries.tsv"), ("profile", "mass_profile.tsv")):
        path = preparation_dir / filename
        _same_identity(scan[field], path)
        if scan[field] != preparation["files"][filename]:
            raise ValueError(f"Scan {field} disagrees with the prepared source")
    for name in ("patterns", "owners", "windows", "population", "evidence_scope"):
        path = preparation_dir / f"{name}.parquet"
        _same_identity(preparation["files"][path.name], path)
    _same_identity(scan["reference"], Path(scan["reference"]["path"]))
    for field in ("native_engine", "stats"):
        _same_identity(scan[field], Path(scan[field]["path"]))
    _scan_coverage(scan, preparation, scan_path, shard_count)
    metadata = runner.identity(metadata_path)
    return scan, preparation, metadata, runner.identity(scan_path)


def _scan_coverage(scan: dict, preparation: dict, scan_path: Path, shard_count: int) -> None:
    scan_root = scan_path.resolve().parent
    _same_identity(scan["stats"], scan_root / "shards" / "stats.json")
    shards = scan.get("shards")
    if not isinstance(shards, list) or len(shards) != shard_count:
        raise ValueError("Incomplete scan shard inventory")
    for index, record in enumerate(shards):
        _same_identity(record, scan_root / "shards" / f"shard_{index}.tsv")
    stats = runner.read_json(scan["stats"]["path"])
    expected = {
        "reference_kind": "uhgp90",
        "size": scan["reference"]["size"],
        "query_count": preparation["searchable_patterns"],
        "threads": scan["threads"],
        "shards": shard_count,
        "sample_fraction": 1.0,
        "scan_mode": "full",
        "complete": True,
    }
    for key, value in expected.items():
        if stats.get(key) != value:
            raise ValueError(f"Native scan stats disagree on {key}: {stats.get(key)!r} != {value!r}")
    if Path(stats["path"]).resolve() != Path(scan["reference"]["path"]).resolve():
        raise ValueError("Native scan reference path disagrees with its identity")


def _tsv_batches(path: Path, columns: dict[str, pa.DataType]) -> pacsv.CSVStreamingReader:
    return pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=8 * 1024 * 1024, use_threads=True),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(
            include_columns=list(columns),
            column_types=columns,
            strings_can_be_null=True,
            null_values=[""],
        ),
    )


HIT_GENOME_SCHEMA = pa.schema([("pattern_id", pa.int64()), ("mass", pa.int64()), ("genome", pa.string())])
OWNER_GENOME_SCHEMA = pa.schema([("owner_id", pa.int64()), ("genome", pa.string())])
PEPTIDE_GENOME_SCHEMA = pa.schema([("norm", pa.string()), ("genome", pa.string())])


def _ready_patterns(path: Path, output: Path) -> np.ndarray:
    count = pq.ParquetFile(path).metadata.num_rows
    ready = np.lib.format.open_memmap(output, mode="w+", dtype=np.bool_, shape=(count,))
    offset = 0
    for batch in files.scan_batches(path, columns=["pattern_id", "status"]):
        identifiers = batch.column(0).to_numpy(zero_copy_only=False)
        if not np.array_equal(identifiers, np.arange(offset, offset + len(batch))):
            raise ValueError("Prepared native pattern IDs are not dense and ordered")
        ready[offset : offset + len(batch)] = pc.equal(batch.column(1), "ready").to_numpy(zero_copy_only=False)
        offset += len(batch)
    ready.flush()
    return ready


def _hit_batches(scan: dict, ready: np.ndarray) -> Iterator[pa.RecordBatch]:
    columns = {"pattern_id": pa.int64(), "neutral_mass_units": pa.int64(), "protein": pa.string(), "taxid": pa.int64()}
    for record in scan["shards"]:
        path = Path(record["path"])
        with path.open(newline="") as stream:
            if next(csv.reader(stream, delimiter="\t"), None) != runner.HIT_HEADER:
                raise ValueError(f"Unexpected native hit columns: {path}")
        try:
            with _tsv_batches(path, columns) as batches:
                for batch in batches:
                    pattern, mass, protein, taxid = (batch.column(name) for name in columns)
                    if any(column.null_count for column in (pattern, mass, protein, taxid)):
                        raise ValueError(f"Invalid UHGP-100 native hit records: {path}")
                    invalid = pc.or_(
                        pc.or_(pc.not_equal(taxid, 0), pc.less_equal(mass, 0)),
                        pc.or_(pc.less(pattern, 0), pc.equal(protein, "")),
                    )
                    if pc.any(invalid).as_py():
                        raise ValueError(f"Invalid UHGP-100 native hit records: {path}")
                    identifiers = pattern.to_numpy(zero_copy_only=False)
                    if np.any(identifiers >= len(ready)) or not np.all(ready[identifiers]):
                        raise ValueError("Native scan contains unknown/unseeded pattern hits")
                    genomes = pc.fill_null(
                        pc.struct_field(pc.extract_regex(protein, r"^(?P<genome>MGYG[0-9]+)_[0-9]+$"), "genome"), ""
                    )
                    yield pa.RecordBatch.from_arrays([pattern, mass, genomes], schema=HIT_GENOME_SCHEMA)
        except pa.ArrowInvalid as error:
            raise ValueError(f"Invalid UHGP-100 native hit records: {path}") from error


def _owner_genomes(windows: Path, index: PatternMassIndex) -> Iterator[dict]:
    for batch in files.scan_batches(windows):
        for window in batch.to_pylist():
            for matched in index.batches(window["pattern_id"], window["low"], window["high"]):
                for genome in matched.column("genome").to_pylist():
                    yield {"owner_id": window["owner_id"], "genome": genome}


def _metadata_batches(metadata_path: Path) -> Iterator[pa.RecordBatch]:
    with metadata_path.open(newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"), [])
    if header.count("Genome") != 1 or header.count("Lineage") != 1:
        raise ValueError("GTDB metadata must contain exactly one Genome and Lineage column")
    schema = pa.schema(
        [
            ("genome", pa.string()),
            ("lineage", pa.string()),
            ("valid", pa.bool_()),
            *[(name, pa.string()) for _, name in RANKS],
        ]
    )
    expression = "^" + ";".join(f"(?P<{name}>{prefix}__[^;]*)" for prefix, name in RANKS) + "$"
    with _tsv_batches(metadata_path, {"Genome": pa.string(), "Lineage": pa.string()}) as batches:
        for batch in batches:
            lineage = batch.column("Lineage")
            ranks = pc.extract_regex(lineage, expression)
            values = []
            for prefix, name in RANKS:
                value = pc.utf8_trim_whitespace(pc.struct_field(ranks, name))
                values.append(pc.if_else(pc.equal(value, f"{prefix}__"), None, value))
            valid = pc.and_(pc.invert(pc.is_null(ranks)), pc.invert(pc.is_null(values[0])))
            yield pa.RecordBatch.from_arrays([batch.column("Genome"), lineage, valid, *values], schema=schema)


def _metadata_rows(relation: files.Relation) -> Iterator[dict]:
    for genome, rows in groupby(files.scan_rows(relation), key=lambda row: row["genome"]):
        first = None
        consistent = True
        for row in rows:
            if first is None:
                first = row
            consistent &= row["lineage"] is not None and row["lineage"] == first["lineage"]
        yield {
            "genome": genome,
            "valid": consistent and first["valid"],
            **{name: first[name] if consistent else None for _, name in RANKS},
        }


def _taxa_rows(joined: files.Relation, key: str) -> Iterator[dict]:
    for identity, rows in groupby(files.scan_rows(joined), key=lambda row: row[key]):
        count = unresolved = 0
        lineage = None
        filled = [True] * len(RANKS)
        for row in rows:
            count += 1
            unresolved += row["valid"] is not True
            ranks = [row[name] for _, name in RANKS]
            if lineage is None:
                lineage = ranks
            for rank, value in enumerate(ranks):
                filled[rank] &= value is not None and value == lineage[rank]
        prefix = []
        for rank, (_, _name) in enumerate(RANKS):
            if not filled[rank]:
                break
            prefix.append(lineage[rank])
        yield {
            key: identity,
            "hit_genome_count": count,
            "unresolved_genome_count": unresolved,
            **{f"gtdb_{name}": prefix[index] if index < len(prefix) else None for index, (_, name) in enumerate(RANKS)},
        }


def _taxa_relation(
    genomes: files.Relation, key: str, metadata: files.Relation, scratch: Path, memory_bytes: int
) -> files.Relation:
    ordered = files.external_sort(
        genomes, scratch / f"{key}_genomes.parquet", ("genome", key), memory_bytes=memory_bytes
    )
    join_schema = pa.schema(
        [ordered.schema.field(key), ("valid", pa.bool_()), *[(name, pa.string()) for _, name in RANKS]]
    )
    joined = files.merge_join(
        ordered, metadata, ("genome",), ("genome",), join_schema, how="left", memory_bytes=memory_bytes
    )
    ranked = files.sort_relation(
        joined, join_schema, (key,), scratch / f"{key}_lineages.parquet", memory_bytes=memory_bytes
    )
    schema = pa.schema(
        [
            ordered.schema.field(key),
            ("hit_genome_count", pa.int64()),
            ("unresolved_genome_count", pa.int64()),
            *[(f"gtdb_{name}", pa.string()) for _, name in RANKS],
        ]
    )
    path = scratch / f"{key}_taxa.parquet"
    count = files.write_rows(path, schema, _taxa_rows(ranked, key))
    return files.Relation((path,), schema, (key,), count)


def _result_schema(name: str) -> pa.Schema:
    fields = (
        [
            ("owner_id", pa.int64()),
            ("sample", pa.string()),
            ("source", pa.string()),
            ("norm", pa.string()),
            ("pattern_id", pa.int64()),
            ("evidence_complete", pa.bool_()),
            ("evidence_status", pa.string()),
            ("pattern_status", pa.string()),
        ]
        if name == "owner"
        else [
            ("norm", pa.string()),
            ("catalogue", pa.bool_()),
            ("appended", pa.bool_()),
            ("owner_count", pa.int64()),
            ("population_memberships", pa.int64()),
            ("population_coverage_complete", pa.bool_()),
            ("unseeded_owner_count", pa.int64()),
        ]
    )
    return pa.schema(
        [
            *fields,
            ("search_complete", pa.bool_()),
            ("taxonomy_complete", pa.bool_()),
            ("has_compatible_hit", pa.bool_()),
            ("hit_genome_count", pa.int64()),
            ("unresolved_genome_count", pa.int64()),
            ("status", pa.string()),
            *[(f"gtdb_{rank}", pa.string()) for _, rank in RANKS],
            ("all_hit_gtdb_lineage", pa.string()),
            ("gtdb_lca_rank", pa.string()),
        ]
    )


def _result_rows(rows: Iterable[dict], name: str) -> Iterator[dict]:
    for row in rows:
        hit_count = row["hit_genome_count"] or 0
        unresolved = row["unresolved_genome_count"] or 0
        if name == "owner":
            search_complete = row["pattern_status"] == "ready" and row["evidence_complete"]
            status = (
                "no_seed"
                if row["pattern_status"] != "ready"
                else "incomplete_evidence"
                if not search_complete
                else "unresolved_missing_metadata"
                if unresolved
                else "complete_hit"
                if hit_count
                else "complete_no_hit"
            )
        else:
            search_complete = row["population_coverage_complete"] and row["unseeded_owner_count"] == 0
            status = (
                "incomplete_evidence"
                if not row["population_coverage_complete"]
                else "no_seed"
                if row["unseeded_owner_count"] and not hit_count
                else "incomplete_no_seed"
                if row["unseeded_owner_count"]
                else "unresolved_missing_metadata"
                if unresolved
                else "complete_hit"
                if hit_count
                else "complete_no_hit"
            )
        complete = bool(search_complete and not unresolved)
        lineage = []
        for _, rank in RANKS:
            value = row[f"gtdb_{rank}"] if complete and hit_count else None
            row[f"gtdb_{rank}"] = value
            if value is not None:
                lineage.append(value)
        if name == "owner":
            row["evidence_status"] = row["status"]
        row.update(
            search_complete=bool(search_complete),
            taxonomy_complete=complete,
            has_compatible_hit=bool(hit_count),
            hit_genome_count=hit_count,
            unresolved_genome_count=unresolved,
            status=status,
            all_hit_gtdb_lineage=";".join(lineage) if lineage else None,
            gtdb_lca_rank=RANKS[len(lineage) - 1][1] if lineage else "root" if complete and hit_count else None,
        )
        yield row


def _membership_counts(owners: files.Relation) -> Iterator[dict]:
    for key, rows in groupby(files.scan_rows(owners), key=lambda row: (row["sample"], row["source"], row["norm"])):
        count = unseeded = 0
        for row in rows:
            count += 1
            unseeded += row["pattern_status"] != "ready"
        yield {
            "sample": key[0],
            "source": key[1],
            "norm": key[2],
            "owner_count": count,
            "unseeded_owner_count": unseeded,
        }


def _coverage_rows(memberships: files.Relation) -> Iterator[dict]:
    for norm, rows in groupby(files.scan_rows(memberships), key=lambda row: row["norm"]):
        count = owners = unseeded = 0
        complete = True
        catalogue = appended = False
        for row in rows:
            count += 1
            owners += row["owner_count"] or 0
            unseeded += row["unseeded_owner_count"] or 0
            complete &= row["complete"] is True and (row["owner_count"] or 0) > 0
            catalogue |= row["source"] == "catalogue"
            appended |= row["source"] == "appended"
        yield {
            "norm": norm,
            "catalogue": catalogue,
            "appended": appended,
            "owner_count": owners,
            "population_memberships": count,
            "population_coverage_complete": complete,
            "unseeded_owner_count": unseeded,
        }


def _publish_results(relation: files.Relation, name: str, output: Path) -> tuple[int, dict]:
    counts = Counter()

    def rows() -> Iterator[dict]:
        for row in _result_rows(files.scan_rows(relation), name):
            counts[row["status"]] += 1
            yield row

    count = files.write_rows(output / f"{name}_gtdb_lca.parquet", _result_schema(name), rows())
    return count, dict(sorted(counts.items()))


def _qualified_owners(source: Path, scratch: Path, memory_bytes: int) -> files.Relation:
    original_owner_schema = pq.read_schema(source / "owners.parquet")
    owners = files.external_sort(
        source / "owners.parquet", scratch / "owners_by_pattern.parquet", ("pattern_id",), memory_bytes=memory_bytes
    )
    pattern_schema = pa.schema([("pattern_id", pa.int64()), ("pattern_status", pa.string())])

    def pattern_batches() -> Iterator[pa.RecordBatch]:
        for batch in files.scan_batches(source / "patterns.parquet", columns=["pattern_id", "status"]):
            yield pa.RecordBatch.from_arrays(batch.columns, schema=pattern_schema)

    patterns = files.sort_relation(
        pattern_batches(), pattern_schema, ("pattern_id",), scratch / "patterns.parquet", memory_bytes=memory_bytes
    )
    qualified_schema = pa.schema([*original_owner_schema, pattern_schema.field("pattern_status")])
    return files.sort_relation(
        files.merge_join(
            owners, patterns, ("pattern_id",), ("pattern_id",), qualified_schema, memory_bytes=memory_bytes
        ),
        qualified_schema,
        ("owner_id",),
        scratch / "qualified_owners.parquet",
        memory_bytes=memory_bytes,
    )


def _reduce_files(
    scan: dict, preparation: dict, metadata_path: Path, output: Path, resources: tuple[Path, int]
) -> dict:
    scratch, memory_bytes = resources
    source = Path(preparation["files"]["owners.parquet"]["path"]).parent
    ready = _ready_patterns(source / "patterns.parquet", scratch / "ready.npy")
    hits = files.sort_relation(
        _hit_batches(scan, ready),
        HIT_GENOME_SCHEMA,
        tuple(HIT_GENOME_SCHEMA.names),
        scratch / "hits.parquet",
        memory_bytes=memory_bytes,
        unique=True,
    )
    index = PatternMassIndex(hits, scratch, memory_bytes, payload_columns=("genome",))
    owner_path = scratch / "owner_genomes_unsorted.parquet"
    try:
        files.write_rows(owner_path, OWNER_GENOME_SCHEMA, _owner_genomes(source / "windows.parquet", index))
    finally:
        index.close()
    owner_genomes = files.external_sort(
        owner_path, scratch / "owner_genomes.parquet", ("owner_id", "genome"), memory_bytes=memory_bytes, unique=True
    )
    owner_norm_schema = pa.schema([("owner_id", pa.int64()), ("norm", pa.string())])
    owner_norms = files.sort_relation(
        files.scan_batches(source / "owners.parquet", columns=owner_norm_schema.names),
        owner_norm_schema,
        ("owner_id",),
        scratch / "owner_norms.parquet",
        memory_bytes=memory_bytes,
    )
    peptide_genomes = files.sort_relation(
        files.merge_join(
            owner_genomes, owner_norms, ("owner_id",), ("owner_id",), PEPTIDE_GENOME_SCHEMA, memory_bytes=memory_bytes
        ),
        PEPTIDE_GENOME_SCHEMA,
        ("norm", "genome"),
        scratch / "peptide_genomes.parquet",
        memory_bytes=memory_bytes,
        unique=True,
    )
    raw_schema = pa.schema(
        [
            ("genome", pa.string()),
            ("lineage", pa.string()),
            ("valid", pa.bool_()),
            *[(name, pa.string()) for _, name in RANKS],
        ]
    )
    raw_metadata = files.sort_relation(
        _metadata_batches(metadata_path),
        raw_schema,
        ("genome", "lineage"),
        scratch / "metadata_raw.parquet",
        memory_bytes=memory_bytes,
    )
    metadata_schema = pa.schema(
        [raw_schema.field("genome"), raw_schema.field("valid"), *[raw_schema.field(name) for _, name in RANKS]]
    )
    metadata_count = files.write_rows(scratch / "metadata.parquet", metadata_schema, _metadata_rows(raw_metadata))
    metadata = files.Relation((scratch / "metadata.parquet",), metadata_schema, ("genome",), metadata_count)
    owner_taxa = _taxa_relation(owner_genomes, "owner_id", metadata, scratch, memory_bytes)
    peptide_taxa = _taxa_relation(peptide_genomes, "norm", metadata, scratch, memory_bytes)
    qualified = _qualified_owners(source, scratch, memory_bytes)
    qualified_schema = qualified.schema
    owner_result_schema = pa.schema(
        [*qualified_schema, *[field for field in owner_taxa.schema if field.name != "owner_id"]]
    )
    owner_result = files.sort_relation(
        files.merge_join(
            qualified,
            owner_taxa,
            ("owner_id",),
            ("owner_id",),
            owner_result_schema,
            how="left",
            memory_bytes=memory_bytes,
        ),
        owner_result_schema,
        ("owner_id",),
        scratch / "owner_result.parquet",
        memory_bytes=memory_bytes,
    )
    membership_keys = ("sample", "source", "norm")
    by_membership = files.external_sort(
        qualified, scratch / "owners_by_membership.parquet", membership_keys, memory_bytes=memory_bytes
    )
    count_schema = pa.schema(
        [
            *(qualified_schema.field(name) for name in membership_keys),
            ("owner_count", pa.int64()),
            ("unseeded_owner_count", pa.int64()),
        ]
    )
    counts_path = scratch / "membership_counts.parquet"
    count_rows = files.write_rows(counts_path, count_schema, _membership_counts(by_membership))
    owner_counts = files.Relation((counts_path,), count_schema, membership_keys, count_rows)
    population = files.external_sort(
        source / "population.parquet", scratch / "population.parquet", ("sample", "source"), memory_bytes=memory_bytes
    )
    scope_schema = pa.schema([("sample", pa.string()), ("source", pa.string()), ("complete", pa.bool_())])
    scope = files.sort_relation(
        files.scan_batches(source / "evidence_scope.parquet", columns=scope_schema.names),
        scope_schema,
        ("sample", "source"),
        scratch / "scope.parquet",
        memory_bytes=memory_bytes,
    )
    population_schema = pa.schema([*population.schema, scope_schema.field("complete")])
    scoped = files.sort_relation(
        files.merge_join(
            population,
            scope,
            ("sample", "source"),
            ("sample", "source"),
            population_schema,
            how="left",
            memory_bytes=memory_bytes,
        ),
        population_schema,
        membership_keys,
        scratch / "scoped.parquet",
        memory_bytes=memory_bytes,
    )
    membership_schema = pa.schema(
        [*population_schema, count_schema.field("owner_count"), count_schema.field("unseeded_owner_count")]
    )
    memberships = files.sort_relation(
        files.merge_join(
            scoped,
            owner_counts,
            membership_keys,
            membership_keys,
            membership_schema,
            how="left",
            memory_bytes=memory_bytes,
        ),
        membership_schema,
        ("norm",),
        scratch / "memberships.parquet",
        memory_bytes=memory_bytes,
    )
    coverage_schema = pa.schema(list(_result_schema("peptide"))[:7])
    coverage_path = scratch / "coverage.parquet"
    coverage_count = files.write_rows(coverage_path, coverage_schema, _coverage_rows(memberships))
    coverage = files.Relation((coverage_path,), coverage_schema, ("norm",), coverage_count)
    peptide_result_schema = pa.schema(
        [*coverage_schema, *[field for field in peptide_taxa.schema if field.name != "norm"]]
    )
    peptide_result = files.sort_relation(
        files.merge_join(
            coverage, peptide_taxa, ("norm",), ("norm",), peptide_result_schema, how="left", memory_bytes=memory_bytes
        ),
        peptide_result_schema,
        ("norm",),
        scratch / "peptide_result.parquet",
        memory_bytes=memory_bytes,
    )
    owner_count, owner_status = _publish_results(owner_result, "owner", output)
    peptide_count, peptide_status = _publish_results(peptide_result, "peptide", output)
    if owner_count != preparation["owners"] or peptide_count != preparation["population"]["peptide_count"]:
        raise ValueError("Reduction lost prepared owners or frozen cohort peptides")
    return {"owner": owner_status, "peptide": peptide_status}


@app.command()
def reduce(
    scan: Path = typer.Option(..., help="Completed UHGP-100 native SCAN.json"),
    metadata: Path = typer.Option(..., help="UHGP genome metadata TSV (Genome, Lineage)"),
    output: Path = typer.Option(..., help="Fresh reduction output directory"),
    threads: int = typer.Option(4, min=1),
    memory_gb: int = typer.Option(16, min=1),
) -> None:
    """Reduce all owner-compatible native hits to GTDB common seven-rank lineage."""
    if output.exists():
        raise ValueError("Use a fresh reduction output directory")
    scan_state, preparation, metadata_identity, scan_identity = _inputs(scan, metadata)
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "reduce.log")
    arrow_threads = min(threads, len(os.sched_getaffinity(0)))
    pa.set_cpu_count(arrow_threads)
    pa.set_io_thread_count(arrow_threads)
    started = time.monotonic()
    stage = ["loading frozen owners"]
    stop = Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            logger.info("GTDB reduction stage={} elapsed={:.0f}s", stage[0], time.monotonic() - started)

    monitor = Thread(target=heartbeat, daemon=True)
    with TemporaryDirectory(prefix="uhgp-gtdb-") as scratch:
        monitor.start()
        try:
            stage[0] = "reducing complete owner-window-compatible genome files"
            counts = _reduce_files(scan_state, preparation, metadata, output, (Path(scratch), memory_gb * 1024**3))
        finally:
            stop.set()
            monitor.join()
    report = {
        "schema": "uhgp100_gtdb_reduction/v1",
        "complete": True,
        "scientific_model": runner.MODEL,
        "scan": scan_identity,
        "preparation": scan_state["preparation"],
        "reference": scan_state["reference"],
        "query": scan_state["query"],
        "profile": scan_state["profile"],
        "native_engine": scan_state["native_engine"],
        "stats": scan_state["stats"],
        "shards": scan_state["shards"],
        "mapping": {
            name: preparation["files"][name]
            for name in (
                "patterns.parquet",
                "owners.parquet",
                "windows.parquet",
                "population.parquet",
                "evidence_scope.parquet",
            )
        },
        "metadata": metadata_identity,
        "producers": {
            "reducer": runner.identity(__file__),
            "file_relations": runner.identity(files.__file__),
            "pattern_mass": runner.identity(pattern_mass.__file__),
        },
        "population": preparation["population"],
        "status_counts": counts,
        "outputs": {
            name: runner.identity(output / name) for name in ("owner_gtdb_lca.parquet", "peptide_gtdb_lca.parquet")
        },
        "semantics": "GTDB rank-name common prefix across every owner-window-compatible UHGP-100 protein genome; not NCBI TaxIDs. Any invalid protein or missing/invalid genome lineage leaves taxonomic LCA unresolved.",
    }
    runner.write_json(output / "COMPLETION.json", report)


if __name__ == "__main__":
    app()
