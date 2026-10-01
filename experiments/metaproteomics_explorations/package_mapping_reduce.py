"""Reduce package-sequence searches without expanding variants onto spectral owners."""

import math
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from itertools import groupby
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage
from outputs.anchor_mapping_runner import (
    check_identity,
    identity,
    read_json,
    result_status,
    taxonomy_resolver,
    write_json,
)

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
BATCH_SIZE = 65536
OUTCOME_FIELDS = [
    ("population_coverage_complete", pa.bool_()),
    ("search_complete", pa.bool_()),
    ("taxonomy_complete", pa.bool_()),
    ("known_hit_lca", pa.int64()),
    ("all_hit_lca", pa.int64()),
    ("known_hit_name", pa.string()),
    ("known_hit_rank", pa.string()),
    ("all_hit_name", pa.string()),
    ("all_hit_rank", pa.string()),
    ("invalid_taxid_count", pa.int64()),
    ("uniref_hit", pa.bool_()),
    ("uhgp90_hit", pa.bool_()),
    ("uniref_search_complete", pa.bool_()),
    ("uhgp_search_complete", pa.bool_()),
    ("host_crap_present", pa.bool_()),
    ("host_crap_search_complete", pa.bool_()),
    ("status", pa.string()),
]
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
        *OUTCOME_FIELDS,
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
        ("owner_count", pa.int64()),
        *OUTCOME_FIELDS,
    ]
)
MEMBERSHIP_SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("norm", pa.string()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
    ]
)


class _Progress:
    def __init__(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("progress_seconds must be finite and positive")
        self.seconds = seconds
        self.last = time.monotonic()

    def __call__(self, message: str, *args: object, stage: bool = False) -> None:
        now = time.monotonic()
        if stage or now - self.last >= self.seconds:
            logger.info(message, *args)
            self.last = now


class _Identities:
    def __init__(self) -> None:
        self.checked = {}

    def check(self, record: dict, *, digest: bool = False) -> Path:
        if not isinstance(record, dict) or not {"path", "size", "mtime_ns", "sha256"} <= record.keys():
            raise ValueError("Missing complete file identity")
        path = str(Path(record["path"]).resolve())
        previous = self.checked.get(path)
        if previous is not None:
            if previous[0] != record:
                raise ValueError(f"Conflicting identities for {path}")
            if previous[1] or not digest:
                return Path(path)
        checked = check_identity(record, digest=digest)
        self.checked[path] = (record, digest)
        return checked

    def recheck(self) -> None:
        for record, _ in self.checked.values():
            check_identity(record)


def _manifest_path(path: Path, filename: str) -> Path:
    path = Path(path)
    return path / filename if path.is_dir() else path


def _check_bound_sources(preparation: dict, scan: dict, checks: _Identities) -> None:
    if scan.get("references") != preparation["references"]:
        raise ValueError("Scan reference identities differ from preparation")
    if scan.get("scanned_references") != list(REFERENCES):
        raise ValueError("Scan does not cover all required reference kinds")
    if set(preparation["references"]) != {*REFERENCES, "nodes", "names"}:
        raise ValueError("Preparation does not bind all required references")
    if set(preparation["auxiliary_taxonomy"]) != {"merged.dmp", "delnodes.dmp"}:
        raise ValueError("Preparation does not bind merged/deleted taxonomy")
    for record in (*preparation["auxiliary_taxonomy"].values(), *preparation["references"].values()):
        checks.check(record)
    checks.check(preparation["input_preparation"], digest=True)
    checks.check(preparation["cohort_input_manifest"], digest=True)
    for manifest in (preparation, scan):
        if not manifest.get("producers"):
            raise ValueError("Missing producer identities")
        for record in manifest["producers"].values():
            checks.check(record, digest=True)


def _scan_grid(preparation: dict, scan: dict) -> set[tuple[str, int]]:
    partitions = scan.get("partitions")
    if type(partitions) is not int or partitions < 1:
        raise ValueError("Invalid scan partition count")
    selected = scan.get("selected_partitions", [])
    if (
        not selected
        or any(type(partition) is not int or not 0 <= partition < partitions for partition in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Scan selected partitions are invalid")
    chunk_residues = scan.get("chunk_residues")
    if type(chunk_residues) is not int or chunk_residues < 1:
        raise ValueError("Invalid scan chunk size")
    partition_counts = {
        reference: min(
            partitions, max(1, (preparation["references"][reference]["size"] + chunk_residues - 1) // chunk_residues)
        )
        for reference in REFERENCES
    }
    if scan.get("partition_counts") != partition_counts:
        raise ValueError("Scan reference partition counts are inconsistent")
    expected = {(reference, partition) for reference in REFERENCES for partition in range(partition_counts[reference])}
    if {key for key in expected if key[1] in selected} != expected:
        raise ValueError("Scan selected partitions are not the complete exact set")
    return expected


def _check_scan_shards(preparation: dict, scan: dict, expected: set[tuple[str, int]]) -> None:
    seen = set()
    shard_paths = set()
    for shard in scan.get("shards", []):
        key = (shard.get("reference"), shard.get("partition"))
        if key not in expected or key in seen:
            raise ValueError(f"Duplicate or unexpected scan partition: {key}")
        if shard.get("queries_consumed") is not True:
            raise ValueError(f"Scan partition did not consume all queries: {key}")
        path = str(Path(shard["output"]["path"]).resolve())
        if path in shard_paths:
            raise ValueError("A hit shard is reused for multiple partitions")
        if type(shard.get("hit_count")) is not int or shard["hit_count"] < 0:
            raise ValueError("Invalid shard hit count")
        size = preparation["references"][key[0]]["size"]
        count = scan["partition_counts"][key[0]]
        expected_bytes = size * (key[1] + 1) // count - size * key[1] // count
        if shard.get("bytes") != expected_bytes or type(shard.get("records")) is not int or shard["records"] < 0:
            raise ValueError(f"Invalid reference partition consumption: {key}")
        chunks = shard.get("chunks")
        visits = shard.get("query_visits")
        if (
            type(chunks) is not int
            or chunks < 0
            or type(visits) is not int
            or visits != chunks * preparation["query_counts"]["searchable"]
            or (shard["records"] > 0 and chunks == 0)
        ):
            raise ValueError(f"Incomplete partition query coverage: {key}")
        seen.add(key)
        shard_paths.add(path)
    if seen != expected:
        raise ValueError("Scan is missing reference partitions")


def _validate_manifests(prepared: Path, scan_output: Path, checks: _Identities) -> tuple[dict, dict, dict, dict]:
    preparation_path = _manifest_path(prepared, "PREPARATION.json").resolve()
    scan_path = _manifest_path(scan_output, "SCAN.json").resolve()
    preparation = read_json(preparation_path)
    scan = read_json(scan_path)
    if preparation.get("schema") != "package_mapping_preparation/v1" or preparation.get("complete") is not True:
        raise ValueError("Package preparation is incompatible or incomplete")
    if scan.get("schema") != "package_mapping_scan/v1" or scan.get("complete") is not True:
        raise ValueError("Package scan is incompatible or incomplete; probes cannot be reduced")
    if scan.get("execution_complete") is not True or scan.get("queries_consumed") is not True:
        raise ValueError("Scan execution or query coverage is incomplete")
    if any(manifest.get("scientific_model") != MODEL for manifest in (preparation, scan)):
        raise ValueError("Scientific model does not match package mapping")
    if any(manifest.get("policy") != POLICY for manifest in (preparation, scan)):
        raise ValueError("Package policy is incompatible")
    prepared_identity = identity(preparation_path)
    scan_identity = identity(scan_path)
    if scan.get("preparation") != prepared_identity:
        raise ValueError("Scan preparation identity mismatch")
    checks.check(prepared_identity)
    checks.check(scan_identity)
    _check_bound_sources(preparation, scan, checks)
    _check_scan_shards(preparation, scan, _scan_grid(preparation, scan))
    if scan.get("queries") != preparation.get("query_counts"):
        raise ValueError("Scan query census differs from preparation")
    return preparation, scan, prepared_identity, scan_identity


def _reject_row(db: sqlite3.Connection, query: str, message: str) -> None:
    if db.execute(query).fetchone() is not None:
        raise ValueError(message)


def _validate_prepared_database(db: sqlite3.Connection, preparation: dict, checks: _Identities) -> dict:
    counts = dict(db.execute("SELECT kind,count(*) FROM prepared.queries GROUP BY kind"))
    searchable = db.execute("SELECT count(*) FROM prepared.queries WHERE searchable=1").fetchone()[0]
    total = sum(counts.values())
    expected = {
        "sequence": counts.get("sequence", 0),
        "bag": counts.get("bag", 0),
        "searchable": searchable,
        "unsearchable": total - searchable,
        "total": total,
    }
    if expected != preparation["query_counts"]:
        raise ValueError("Prepared query census mismatch")
    _reject_row(
        db,
        "SELECT 1 FROM prepared.queries WHERE query_id<1 OR kind NOT IN ('sequence','bag') "
        "OR kind IS NULL OR value IS NULL OR value='' OR searchable NOT IN (0,1) "
        "OR searchable IS NULL OR (kind='sequence' AND searchable<>1) LIMIT 1",
        "Invalid prepared query",
    )
    _reject_row(
        db,
        "SELECT 1 FROM prepared.owners o LEFT JOIN prepared.forms f USING(form_id) "
        "LEFT JOIN prepared.queries q ON q.query_id=o.bag_query_id "
        "WHERE f.form_id IS NULL OR o.norm IS NULL OR o.norm<>f.norm "
        "OR o.sample IS NULL OR o.spectrum IS NULL OR o.source NOT IN ('catalogue','appended') "
        "OR o.source IS NULL "
        "OR o.bag_status IS NULL OR o.bag_status NOT IN ('searchable','unsearchable','not_applicable') "
        "OR (o.bag_status='not_applicable' AND o.bag_query_id IS NOT NULL) "
        "OR (o.bag_status<>'not_applicable' AND (q.query_id IS NULL OR q.kind<>'bag')) "
        "OR (o.bag_status='searchable' AND q.searchable<>1) "
        "OR (o.bag_status='unsearchable' AND q.searchable<>0) LIMIT 1",
        "Invalid owner/form/bag ownership",
    )
    _reject_row(
        db,
        "SELECT 1 FROM prepared.norm_queries n LEFT JOIN prepared.queries q USING(query_id) "
        "WHERE q.query_id IS NULL OR q.kind<>'sequence' OR n.norm IS NULL "
        "OR n.mode IS NULL OR n.mode NOT IN ('exact','mass_swap') LIMIT 1",
        "Invalid normalized sequence ownership",
    )
    _reject_row(
        db,
        "SELECT 1 FROM prepared.form_queries f LEFT JOIN prepared.queries q USING(query_id) "
        "LEFT JOIN prepared.forms p USING(form_id) WHERE q.query_id IS NULL "
        "OR q.kind<>'sequence' OR p.form_id IS NULL LIMIT 1",
        "Invalid modified-form ownership",
    )
    _reject_row(
        db,
        "SELECT 1 FROM (SELECT DISTINCT norm FROM prepared.owners) o "
        "WHERE NOT EXISTS (SELECT 1 FROM prepared.norm_queries n WHERE n.norm=o.norm AND n.mode='exact') "
        "LIMIT 1",
        "Owner peptide lacks an exact query",
    )
    _reject_row(
        db,
        "SELECT 1 FROM prepared.owners o LEFT JOIN prepared.evidence_files e "
        "ON e.file_id=o.evidence_file_id WHERE e.file_id IS NULL OR o.evidence_row IS NULL "
        "OR o.evidence_row<0 LIMIT 1",
        "Owner evidence linkage is invalid",
    )
    owners, norms = db.execute("SELECT count(*),count(DISTINCT norm) FROM prepared.owners").fetchone()
    sources = {
        source: {"owners": count, "norms": distinct}
        for source, count, distinct in db.execute(
            "SELECT source,count(*),count(DISTINCT norm) FROM prepared.owners GROUP BY source"
        )
    }
    population = {"owners": owners, "norms": norms, "sources": sources, "population_coverage_complete": True}
    if set(sources) != {"catalogue", "appended"} or population != preparation.get("population"):
        raise ValueError("Prepared owner/peptide/source census mismatch or population incomplete")
    for path, digest, size, mtime_ns in db.execute("SELECT path,sha256,size,mtime_ns FROM prepared.evidence_files"):
        checks.check({"path": path, "sha256": digest, "size": size, "mtime_ns": mtime_ns})
    return population


def _ingest_shards(db: sqlite3.Connection, scan: dict, checks: _Identities, progress: _Progress) -> int:
    db.executescript("""
        CREATE TABLE query_taxa(query_id INTEGER NOT NULL, taxid INTEGER NOT NULL,
                                PRIMARY KEY(query_id,taxid)) WITHOUT ROWID;
        CREATE TABLE query_presence(query_id INTEGER NOT NULL, reference TEXT NOT NULL,
                                    PRIMARY KEY(query_id,reference)) WITHOUT ROWID;
        CREATE TEMP TABLE batch_queries(query_id INTEGER PRIMARY KEY);
    """)
    consumed = 0
    for shard in sorted(scan["shards"], key=lambda value: (value["reference"], value["partition"])):
        path = checks.check(shard["output"], digest=True)
        parquet = pq.ParquetFile(path)
        if not parquet.schema_arrow.equals(HIT_SCHEMA, check_metadata=False):
            raise ValueError(f"Invalid hit shard schema: {path}")
        if parquet.metadata.num_rows != shard["hit_count"]:
            raise ValueError(f"Hit shard row count mismatch: {path}")
        rows_read = 0
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
            columns = batch.to_pydict()
            query_ids = columns["query_id"]
            if any(value is None for value in query_ids):
                raise ValueError(f"Null query ID in {path}")
            if any(not value for key in ("protein_id", "record_id", "header") for value in columns[key]):
                raise ValueError(f"Missing protein record provenance in {path}")
            taxa = columns["taxid"]
            if shard["reference"] == "uniref100" and any(value is None or value <= 0 for value in taxa):
                raise ValueError(f"Invalid raw UniRef TaxID in {path}")
            with db:
                db.execute("DELETE FROM batch_queries")
                db.executemany("INSERT OR IGNORE INTO batch_queries VALUES(?)", ((value,) for value in query_ids))
                _reject_row(
                    db,
                    "SELECT 1 FROM batch_queries b LEFT JOIN prepared.queries q USING(query_id) "
                    "WHERE q.query_id IS NULL OR q.searchable<>1 LIMIT 1",
                    f"Unknown or unsearchable hit query ID in {path}",
                )
                if shard["reference"] == "uniref100":
                    db.executemany("INSERT OR IGNORE INTO query_taxa VALUES(?,?)", zip(query_ids, taxa, strict=True))
                else:
                    db.executemany(
                        "INSERT OR IGNORE INTO query_presence VALUES(?,?)",
                        ((value, shard["reference"]) for value in query_ids),
                    )
            rows_read += batch.num_rows
            consumed += batch.num_rows
            progress("Reduced {:,} raw protein hits", consumed)
        if rows_read != shard["hit_count"]:
            raise ValueError(f"Did not consume all hit rows: {path}")
    progress("Ingested {:,} hits from {:,} immutable shards", consumed, len(scan["shards"]), stage=True)
    return consumed


def _factor_evidence(db: sqlite3.Connection, progress: _Progress) -> None:
    # Only distinct query taxa/reference presence are joined onto norm/form links.
    # Spectral owners never join all query variants or raw protein records.
    for level, relation, key in (("norm", "norm_queries", "norm"), ("form", "form_queries", "form_id")):
        key_type = "TEXT" if key == "norm" else "INTEGER"
        with db:
            db.execute(
                f"CREATE TABLE {level}_taxa({key} {key_type} NOT NULL,taxid INTEGER NOT NULL,"
                f"PRIMARY KEY({key},taxid)) WITHOUT ROWID"
            )
            db.execute(
                f"INSERT OR IGNORE INTO {level}_taxa SELECT l.{key},t.taxid "  # noqa: S608 -- closed identifier tuples
                f"FROM prepared.{relation} l JOIN query_taxa t USING(query_id)"
            )
            db.execute(
                f"CREATE TABLE {level}_presence({key} {key_type} NOT NULL,reference TEXT NOT NULL,"
                f"PRIMARY KEY({key},reference)) WITHOUT ROWID"
            )
            db.execute(
                f"INSERT OR IGNORE INTO {level}_presence SELECT l.{key},p.reference "  # noqa: S608 -- closed identifier tuples
                f"FROM prepared.{relation} l JOIN query_presence p USING(query_id)"
            )
        progress("Built {}-factored taxonomic and reference evidence", level, stage=True)
    db.executescript("""
        CREATE TABLE population_norms AS
          SELECT norm,count(*) owner_count,max(source='catalogue') catalogue,
                 max(source='appended') appended,min(bag_status<>'unsearchable') search_complete
          FROM prepared.owners GROUP BY norm;
        CREATE UNIQUE INDEX population_norm_key ON population_norms(norm);
        CREATE TABLE population_forms AS SELECT DISTINCT norm,form_id FROM prepared.owners;
        CREATE UNIQUE INDEX population_form_key ON population_forms(norm,form_id);
        CREATE TABLE population_bags AS
          SELECT DISTINCT norm,bag_query_id query_id FROM prepared.owners WHERE bag_query_id IS NOT NULL;
        CREATE UNIQUE INDEX population_bag_key ON population_bags(norm,query_id);
        CREATE TABLE groups AS
          SELECT DISTINCT form_id,coalesce(bag_query_id,-1) bag_key,bag_status FROM prepared.owners;
        CREATE UNIQUE INDEX group_key ON groups(form_id,bag_key,bag_status);
    """)
    progress("Factored peptide and owner ownership relations", stage=True)


def _outcome(
    attribution: Callable[[list[int]], dict], raw_taxids: list[int], references: set[str], *, search_complete: bool
) -> dict:
    values = attribution(raw_taxids)
    all_lca = values["known_hit_lca"] if search_complete and values["taxonomy_complete"] else None
    return {
        "population_coverage_complete": True,
        "search_complete": bool(search_complete),
        "taxonomy_complete": values["taxonomy_complete"],
        "known_hit_lca": values["known_hit_lca"],
        "all_hit_lca": all_lca,
        "known_hit_name": values["known_hit_name"],
        "known_hit_rank": values["known_hit_rank"],
        "all_hit_name": values["known_hit_name"] if all_lca else None,
        "all_hit_rank": values["known_hit_rank"] if all_lca else None,
        "invalid_taxid_count": len(values["invalid_taxids"]),
        "uniref_hit": bool(raw_taxids),
        "uhgp90_hit": "uhgp90" in references,
        "uniref_search_complete": bool(search_complete),
        "uhgp_search_complete": bool(search_complete),
        "host_crap_present": bool({"human", "crap"}.intersection(references)),
        "host_crap_search_complete": bool(search_complete),
        "status": result_status(
            search_complete=search_complete, taxonomy_complete=values["taxonomy_complete"], has_hits=bool(raw_taxids)
        ),
    }


def _owner_groups(db: sqlite3.Connection, attribution: Callable[[list[int]], dict], progress: _Progress) -> None:
    columns = ",".join(
        f"{name} {'INTEGER' if pa.types.is_boolean(dtype) or pa.types.is_integer(dtype) else 'TEXT'}"
        for name, dtype in OUTCOME_FIELDS
    )
    db.execute(
        f"CREATE TABLE group_outcomes(form_id INTEGER,bag_key INTEGER,bag_status TEXT,{columns},"
        "PRIMARY KEY(form_id,bag_key,bag_status)) WITHOUT ROWID"
    )
    names = [name for name, _ in OUTCOME_FIELDS]
    insert = f"INSERT INTO group_outcomes VALUES({','.join('?' for _ in range(3 + len(names)))})"
    pending = []
    count = 0
    for form_id, bag_key, bag_status, norm in db.execute(
        "SELECT g.form_id,g.bag_key,g.bag_status,f.norm FROM groups g "
        "JOIN prepared.forms f USING(form_id) ORDER BY g.form_id,g.bag_key,g.bag_status"
    ):
        raw = [
            row[0]
            for row in db.execute(
                "SELECT taxid FROM norm_taxa WHERE norm=? UNION SELECT taxid FROM form_taxa WHERE form_id=? "
                "UNION SELECT taxid FROM query_taxa WHERE query_id=?",
                (norm, form_id, bag_key),
            )
        ]
        references = {
            row[0]
            for row in db.execute(
                "SELECT reference FROM norm_presence WHERE norm=? UNION SELECT reference FROM form_presence WHERE form_id=? "
                "UNION SELECT reference FROM query_presence WHERE query_id=?",
                (norm, form_id, bag_key),
            )
        }
        result = _outcome(attribution, raw, references, search_complete=bag_status != "unsearchable")
        pending.append((form_id, bag_key, bag_status, *(result[name] for name in names)))
        count += 1
        if len(pending) >= BATCH_SIZE:
            with db:
                db.executemany(insert, pending)
            pending.clear()
        progress("Reduced {:,} distinct owner evidence combinations", count)
    with db:
        db.executemany(insert, pending)
    progress("Reduced {:,} distinct owner evidence combinations", count, stage=True)


def _record_summary(summary: Counter[str], row: dict) -> None:
    summary["rows"] += 1
    summary[f"status:{row['status']}"] += 1
    for key in (
        "population_coverage_complete",
        "search_complete",
        "taxonomy_complete",
        "uniref_hit",
        "uhgp90_hit",
        "host_crap_present",
    ):
        summary[f"{key}:{str(bool(row[key])).lower()}"] += 1


def _write_rows(  # noqa: PLR0913
    path: Path,
    schema: pa.Schema,
    rows: Iterable[dict],
    progress: _Progress,
    label: str,
    summary: Counter[str] | None = None,
) -> int:
    count = 0
    pending = []
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for row in rows:
            if summary is not None:
                _record_summary(summary, row)
            pending.append(row)
            count += 1
            if len(pending) >= BATCH_SIZE:
                writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                pending.clear()
            progress("Wrote {:,} {}", count, label)
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=schema))
    progress("Wrote {:,} {}", count, label, stage=True)
    return count


def _owner_rows(db: sqlite3.Connection) -> Iterator[dict]:
    names = OWNER_SCHEMA.names
    booleans = {name for name, dtype in OUTCOME_FIELDS if pa.types.is_boolean(dtype)}
    cursor = db.execute(
        "SELECT o.owner_id,o.sample,o.source,o.spectrum,o.norm,o.form_id,o.bag_query_id,o.bag_status,"  # noqa: S608 -- fixed Arrow schema
        + ",".join(f"g.{name}" for name, _ in OUTCOME_FIELDS)
        + " FROM prepared.owners o JOIN group_outcomes g ON g.form_id=o.form_id "
        "AND g.bag_key=coalesce(o.bag_query_id,-1) AND g.bag_status=o.bag_status ORDER BY o.owner_id"
    )
    for values in cursor:
        yield {name: bool(value) if name in booleans else value for name, value in zip(names, values, strict=True)}


def _population_evidence(db: sqlite3.Connection, suffix: str, value: str) -> sqlite3.Cursor:
    return db.execute(
        f"SELECT c.norm,t.{value} FROM population_norms c JOIN norm_{suffix} t USING(norm) "  # noqa: S608 -- internal constant identifiers
        f"UNION SELECT c.norm,t.{value} FROM population_forms c JOIN form_{suffix} t USING(form_id) "
        f"UNION SELECT c.norm,t.{value} FROM population_bags c JOIN query_{suffix} t USING(query_id) "
        "ORDER BY 1,2"
    )


def _peptide_rows(db: sqlite3.Connection, attribution: Callable[[list[int]], dict]) -> Iterator[dict]:
    # SQL UNION and merge walks bound memory to one peptide's distinct taxa, not
    # the population's protein hits or all owner candidate sets.
    taxa = iter(groupby(_population_evidence(db, "taxa", "taxid"), key=lambda row: row[0]))
    presence = iter(groupby(_population_evidence(db, "presence", "reference"), key=lambda row: row[0]))
    next_taxa = next(taxa, None)
    next_presence = next(presence, None)
    for norm, owners, catalogue, appended, complete in db.execute(
        "SELECT norm,owner_count,catalogue,appended,search_complete FROM population_norms ORDER BY norm"
    ):
        key = norm
        raw = []
        references = set()
        if next_taxa is not None and next_taxa[0] == key:
            raw = [row[1] for row in next_taxa[1]]
            next_taxa = next(taxa, None)
        if next_presence is not None and next_presence[0] == key:
            references = {row[1] for row in next_presence[1]}
            next_presence = next(presence, None)
        yield {
            "norm": norm,
            "catalogue": bool(catalogue),
            "appended": bool(appended),
            "owner_count": owners,
            **_outcome(attribution, raw, references, search_complete=bool(complete)),
        }
    if next_taxa is not None or next_presence is not None:
        raise ValueError("Evidence includes peptides outside the augmented-search population")


def _membership_rows(db: sqlite3.Connection) -> Iterator[dict]:
    for sample, norm, catalogue, appended in db.execute(
        "SELECT sample,norm,max(source='catalogue'),max(source='appended') "
        "FROM prepared.owners GROUP BY sample,norm ORDER BY sample,norm"
    ):
        yield {"sample": sample, "norm": norm, "catalogue": bool(catalogue), "appended": bool(appended)}


def reduce(prepared: Path, scan_output: Path, output: Path, progress_seconds: float = 60.0) -> dict:
    """Reduce complete AN+ package searches into owner and peptide outcomes.

    Parameters
    ----------
    prepared : pathlib.Path
        Preparation directory or its immutable ``PREPARATION.json`` manifest.
    scan_output : pathlib.Path
        Full-scan directory or its ``SCAN.json`` manifest. Probes are rejected.
    output : pathlib.Path
        New or empty output directory. Raw protein shards remain untouched.
    progress_seconds : float, default=60.0
        Minimum interval between progress messages within a reduction stage.

    Returns
    -------
    dict
        Published reduction manifest, including output identities and census and
        completeness summaries. Execution completion is independent of biological
        search completeness: unsearchable bags remain explicit incomplete results.

    Raises
    ------
    ValueError
        If provenance, query ownership, population counts or partition coverage
        is inconsistent, or the output directory is not empty.
    """
    started = time.perf_counter()
    cpu_started = time.process_time()
    progress = _Progress(progress_seconds)
    checks = _Identities()
    preparation, scan, preparation_identity, scan_identity = _validate_manifests(prepared, scan_output, checks)
    database_path = checks.check(preparation["database"], digest=True)
    if scan.get("query_coverage") != query_coverage(database_path):
        raise ValueError("Scan query coverage identity differs from the prepared database")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Reduction output must be new or empty; partial output cannot be reused")
    db = sqlite3.connect(output / "reduction.sqlite", uri=True)
    owner_summary = Counter()
    peptide_summary = Counter()

    def sqlite_progress() -> int:
        progress("Reducing indexed query evidence and ownership relations")
        return 0

    db.set_progress_handler(sqlite_progress, 1_000_000)
    try:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-131072")
        db.execute("ATTACH DATABASE ? AS prepared", (database_path.resolve().as_uri() + "?mode=ro",))
        population = _validate_prepared_database(db, preparation, checks)
        progress("Validated preparation, augmented-search population and exact partition coverage", stage=True)
        consumed = _ingest_shards(db, scan, checks, progress)
        _factor_evidence(db, progress)
        progress("Resolving the bound immutable NCBI taxonomy", stage=True)
        attribution = taxonomy_resolver(preparation)
        _owner_groups(db, attribution, progress)
        owners = _write_rows(
            output / "owner_outcomes.parquet", OWNER_SCHEMA, _owner_rows(db), progress, "owner outcomes", owner_summary
        )
        peptides = _write_rows(
            output / "peptide_maps.parquet",
            PEPTIDE_SCHEMA,
            _peptide_rows(db, attribution),
            progress,
            "peptide outcomes",
            peptide_summary,
        )
        memberships = _write_rows(
            output / "memberships.parquet",
            MEMBERSHIP_SCHEMA,
            _membership_rows(db),
            progress,
            "sample/peptide memberships",
        )
        if owner_summary["rows"] != population["owners"] or peptide_summary["rows"] != population["norms"]:
            raise ValueError("Reduction lost owners or peptide denominators")
        db.commit()
    finally:
        db.close()
    checks.recheck()
    report = {
        "schema": "package_mapping_reduction/v1",
        "scientific_model": MODEL,
        "policy": POLICY,
        "complete": True,
        "execution_complete": True,
        "search_complete": peptide_summary["search_complete:false"] == 0,
        "preparation": preparation_identity,
        "scan": scan_identity,
        "references": preparation["references"],
        "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
        "population": population,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
        "owners": owners,
        "peptides": peptides,
        "memberships": memberships,
        "raw_hit_count": consumed,
        "raw_shards_retained": True,
        "files": {
            name: identity(output / name)
            for name in ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet", "reduction.sqlite")
        },
        "producers": {
            "reducer": identity(__file__),
            "taxonomy_resolver": identity(taxonomy_resolver.__code__.co_filename),
            "query_coverage": identity(query_coverage.__code__.co_filename),
        },
        "timing": {"elapsed_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started},
        "semantics": "All-mode/all-observation union under package sequence/composition rules, not native mass compatibility. "
        "Owner form/bag evidence is isolated until explicit peptide union. Raw protein shards and prepared "
        "ownership links are immutable and retained; query_taxa and query_presence are sufficient summaries. "
        "Known-hit LCA excludes invalid taxonomy; all-hit LCA/rank require complete search and taxonomy. "
        "Status describes UniRef attribution; other-reference presence is independently visible. "
        "complete certifies complete reduction/population, not that every bag is searchable.",
    }
    write_json(output / "REDUCTION.json", report)
    progress("Published complete reduction of {:,} owners and {:,} peptides", owners, peptides, stage=True)
    return report
