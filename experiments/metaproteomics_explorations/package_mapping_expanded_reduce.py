"""Attribute depth-two/three expansions without changing frozen baseline ownership.

Input contract: expanded PREPARATION binds source_preparation/source_scan, sources,
bag_completeness, query_groups, groups (database, query_coverage, cached,
cached_rows, generated_counts), references, population, policy and producers.
Expanded SCAN binds that preparation and groups of {group, scan, work} identities.
Group scans retain the shared scanner's full partition grid and completion markers.
Cached aliases contain expanded_query_id/old_query_id; source/depth are encoded in
the expanded ID, never inferred by joining an old exact query onto its owners.

Baseline outcomes are recomputed from the immutable original graph and full scan;
a historical reduction is optional provenance, not a source of scientific state.
Only outcomes become incomplete: original owner bag_status is never rewritten.
"""

# SQL interpolation is restricted to fixed schema identifiers and validated integers.
# ruff: noqa: S608

import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations.package_mapping_expanded_rules import MODEL, POLICY
from outputs import anchor_mapping_runner as runner

_SOURCE_SCHEMA = pa.schema(
    [
        ("source_id", pa.int64()),
        ("kind", pa.string()),
        ("value", pa.string()),
        ("original_bag_query_id", pa.int64()),
    ]
)
_CACHED_SCHEMA = pa.schema([("expanded_query_id", pa.int64()), ("old_query_id", pa.int64())])
_COMPLETENESS_SCHEMA = pa.schema([("source_id", pa.int64()), ("first_unsearchable_depth", pa.int32())])
_QUERY_SCHEMA = pa.schema([("query_id", pa.int64()), ("kind", pa.string()), ("searchable", pa.int64())])
_CATALOG_SCHEMA = pa.schema(
    [
        ("query_id", pa.int64()),
        ("kind", pa.string()),
        ("value", pa.string()),
        ("searchable", pa.int64()),
    ]
)
_COUNT_KEYS = ("total", "sequence", "bag", "searchable", "unsearchable")


def _reject(db: duckdb.DuckDBPyConnection, sql: str, message: str) -> None:
    if db.execute(sql).fetchone() is not None:
        raise ValueError(message)


def _parquet(checks: serial._Identities, record: dict, schema: pa.Schema) -> Path:
    path = checks.check(record, digest=True)
    actual = pq.read_schema(path)
    if actual.names != schema.names or any(a.type != b.type for a, b in zip(actual, schema, strict=True)):
        raise ValueError(f"Invalid expanded metadata schema: {path}")
    return path


def _producers(manifest: dict, checks: serial._Identities) -> None:
    if not manifest.get("producers"):
        raise ValueError("Expanded stage is missing producer identities")
    for record in manifest["producers"].values():
        checks.check(record, digest=True)


def _validate(prepared: Path, scan_output: Path, checks: serial._Identities, progress: queries._Progress) -> dict:  # noqa: C901, PLR0912, PLR0915 -- independent provenance invariants
    prepared_path = serial._manifest_path(prepared, "PREPARATION.json").resolve()
    scan_path = serial._manifest_path(scan_output, "SCAN.json").resolve()
    preparation, scan = runner.read_json(prepared_path), runner.read_json(scan_path)
    prepared_identity, scan_identity = runner.identity(prepared_path), runner.identity(scan_path)
    for manifest, schema in ((preparation, "expanded_package_preparation/v1"), (scan, "expanded_package_scan/v1")):
        if manifest.get("schema") != schema or manifest.get("complete") is not True:
            raise ValueError(f"Incomplete or incompatible expanded stage: {schema}")
        if manifest.get("policy") != POLICY or manifest.get("scientific_model") != MODEL:
            raise ValueError("Expanded scientific policy/model mismatch")
        _producers(manifest, checks)
    if scan.get("preparation") != prepared_identity:
        raise ValueError("Expanded scan preparation identity mismatch")
    if scan.get("source_scan") != preparation["source_scan"]:
        raise ValueError("Expanded scan baseline scan identity mismatch")
    if scan.get("execution_complete") is not True or scan.get("queries_consumed") is not True:
        raise ValueError("Expanded scan execution/query coverage is incomplete")
    checks.check(prepared_identity)
    checks.check(scan_identity)
    old_prepared = checks.check(preparation["source_preparation"], digest=True)
    old_scan = checks.check(preparation["source_scan"], digest=True)
    base, base_scan, base_identity, base_scan_identity = serial._validate_manifests(old_prepared, old_scan, checks)
    if base_identity != preparation["source_preparation"] or base_scan_identity != preparation["source_scan"]:
        raise ValueError("Expanded preparation changed its baseline identities")
    for field in ("references", "auxiliary_taxonomy", "population"):
        if preparation.get(field) != base[field]:
            raise ValueError(f"Expanded preparation changed baseline {field}")
    if scan.get("references") != base["references"]:
        raise ValueError("Expanded scan references differ from baseline")
    if preparation.get("source_reduction") is not None:
        historical = runner.read_json(checks.check(preparation["source_reduction"], digest=True))
        if (
            historical.get("schema") != "package_mapping_reduction/v1"
            or historical.get("complete") is not True
            or historical.get("preparation") != base_identity
            or historical.get("scan") != base_scan_identity
        ):
            raise ValueError("Historical reduction does not bind the complete baseline")
        _producers(historical, checks)
    database = checks.check(base["database"], digest=True)
    if scanner.query_coverage(database) != base_scan["query_coverage"]:
        raise ValueError("Baseline query coverage changed")
    with closing(sqlite3.connect(":memory:", uri=True)) as source:
        source.execute("ATTACH DATABASE ? AS prepared", (database.resolve().as_uri() + "?mode=ro&immutable=1",))
        serial._validate_prepared_database(source, base, checks)
    sources = _parquet(checks, preparation["sources"], _SOURCE_SCHEMA)
    completeness = _parquet(checks, preparation["bag_completeness"], _COMPLETENESS_SCHEMA)
    count = preparation.get("query_groups")
    if type(count) is not int or count < 1:
        raise ValueError("Invalid expanded query group count")
    groups = preparation.get("groups", [])
    scan_groups = scan.get("groups", [])
    if (
        len(groups) != count
        or len(scan_groups) != count
        or {g.get("group") for g in groups} != set(range(count))
        or {g.get("group") for g in scan_groups} != set(range(count))
    ):
        raise ValueError("Expanded preparation/scan group coverage is incomplete or duplicated")
    by_group = {g["group"]: g for g in scan_groups}
    validated = []
    shard_paths = set()
    for group in sorted(groups, key=lambda value: value["group"]):
        entry = by_group[group["group"]]
        group_scan_path = checks.check(entry["scan"], digest=True)
        work_path = checks.check(entry["work"], digest=True)
        group_scan, work = runner.read_json(group_scan_path), runner.read_json(work_path)
        if (
            work.get("schema") != "expanded_package_group_work/v1"
            or group_scan.get("schema") != "expanded_package_group_scan/v1"
            or work.get("group") != group["group"]
            or group_scan.get("group") != group["group"]
        ):
            raise ValueError("Expanded group schema or group identity mismatch")
        if group_scan_path.parent != work_path.parent:
            raise ValueError("Group scan and work must share their completion-marker directory")
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        if group_scan.get("work_sha256") != digest:
            raise ValueError("Expanded group work digest mismatch")
        for manifest in (work, group_scan):
            if (
                manifest.get("preparation") != prepared_identity
                or manifest.get("policy") != POLICY
                or manifest.get("scientific_model") != MODEL
                or manifest.get("references") != base["references"]
                or manifest.get("query_coverage") != group["query_coverage"]
            ):
                raise ValueError("Expanded group work/scan binding mismatch")
            _producers(manifest, checks)
            for field in ("partitions", "chunk_residues", "partition_counts"):
                if manifest.get(field) != base_scan[field]:
                    raise ValueError("Expanded scan does not use the complete baseline partition geometry")
        if work.get("database") != group["database"]:
            raise ValueError("Expanded group query database mismatch")
        if any(group_scan.get(field) is not True for field in ("complete", "execution_complete", "queries_consumed")):
            raise ValueError("Expanded group scan is incomplete")
        if group_scan.get("scanned_references") != list(serial.REFERENCES):
            raise ValueError("Expanded group omitted a reference")
        if group_scan.get("queries") != group["query_coverage"]["counts"]:
            raise ValueError("Expanded group query census mismatch")
        pseudo = {"references": base["references"], "query_counts": group["query_coverage"]["counts"]}
        serial._check_scan_shards(pseudo, group_scan, serial._scan_grid(pseudo, group_scan))
        completed = shared._completed(
            group_scan_path.parent, digest, work["partition_counts"], group["query_coverage"]["counts"]["searchable"]
        )
        published = {(s["reference"], s["partition"]): s for s in group_scan["shards"]}
        if completed != published:
            raise ValueError("Expanded scan differs from its committed partition markers")
        indices = {s["shared_index"]["path"]: s["shared_index"] for s in published.values()}
        if sorted(indices.values(), key=lambda x: x["path"]) != sorted(
            group_scan.get("shared_indices", []), key=lambda x: x["path"]
        ):
            raise ValueError("Expanded shared index census mismatch")
        for shard in published.values():
            path = str(Path(shard["output"]["path"]).resolve())
            if path in shard_paths:
                raise ValueError("Expanded hit shard reused across query groups")
            shard_paths.add(path)
        checks.check(group["database"], digest=True)
        cached = _parquet(checks, group["cached"], _CACHED_SCHEMA)
        with pq.ParquetFile(cached) as parquet:
            if parquet.metadata.num_rows != group["cached_rows"]:
                raise ValueError("Cached alias row count mismatch")
        validated.append((group, group_scan))
        progress.emit("Validated expanded query group {}", group["group"])
    return {
        "preparation": preparation,
        "scan": scan,
        "prepared_identity": prepared_identity,
        "scan_identity": scan_identity,
        "base": base,
        "base_scan": base_scan,
        "database": database,
        "sources": sources,
        "completeness": completeness,
        "groups": validated,
    }


def _import_sqlite(db: duckdb.DuckDBPyConnection, path: Path, name: str, schema: pa.Schema) -> None:
    db.register("_batch", pa.Table.from_batches([], schema=schema))
    db.execute(f"CREATE TABLE {name} AS SELECT * FROM _batch")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        cursor = source.execute(f"SELECT {','.join(schema.names)} FROM queries ORDER BY query_id")
        while rows := cursor.fetchmany(serial.BATCH_SIZE):
            db.register(
                "_batch",
                pa.Table.from_arrays(
                    [pa.array([row[i] for row in rows], type=field.type) for i, field in enumerate(schema)],
                    schema=schema,
                ),
            )
            db.execute(f"INSERT INTO {name} SELECT * FROM _batch")
    db.unregister("_batch")


def _baseline(
    db: duckdb.DuckDBPyConnection, inputs: dict, checks: serial._Identities, progress: queries._Progress
) -> dict:
    concurrent._load_prepared(db, inputs["database"])
    _import_sqlite(db, inputs["database"], "old_query_catalog", _CATALOG_SCHEMA)
    db.execute("CREATE TABLE sources AS SELECT * FROM read_parquet(?)", [str(inputs["sources"])])
    db.execute("CREATE TABLE bag_completeness AS SELECT * FROM read_parquet(?)", [str(inputs["completeness"])])
    db.execute("""CREATE TABLE expected_sources AS
        SELECT row_number() OVER(ORDER BY kind_order, norm, query_id)::BIGINT source_id,
               kind,value,query_id original_bag_query_id
        FROM (SELECT 0 kind_order,'sequence' kind,norm AS "value",norm,NULL::BIGINT query_id
              FROM (SELECT DISTINCT norm FROM prepared.owners)
              UNION ALL SELECT 1,'bag',value,NULL,query_id FROM old_query_catalog WHERE kind='bag')""")
    _reject(
        db,
        "(SELECT * FROM sources EXCEPT ALL SELECT * FROM expected_sources) UNION ALL "
        "(SELECT * FROM expected_sources EXCEPT ALL SELECT * FROM sources) LIMIT 1",
        "Expanded sources differ from the complete deterministic baseline source population",
    )
    db.execute("DROP TABLE expected_sources")
    _reject(
        db,
        "SELECT 1 FROM sources WHERE source_id<=0 OR source_id>=2147483648 LIMIT 1",
        "Expanded source ID cannot be encoded in signed int64",
    )
    _reject(
        db,
        "SELECT source_id FROM bag_completeness GROUP BY source_id HAVING count(*)<>1 LIMIT 1",
        "Duplicate bag completeness source",
    )
    _reject(
        db,
        "SELECT 1 FROM bag_completeness WHERE source_id IS NULL OR first_unsearchable_depth IS NULL "
        "OR first_unsearchable_depth NOT BETWEEN 0 AND 3 LIMIT 1",
        "Invalid expanded bag completeness",
    )
    _reject(
        db,
        "SELECT 1 FROM bag_completeness b FULL JOIN sources s ON b.source_id=s.source_id AND s.kind='bag' "
        "WHERE (s.kind='bag' AND b.source_id IS NULL) OR (b.source_id IS NOT NULL AND s.source_id IS NULL) LIMIT 1",
        "Expanded bag completeness does not cover exactly the original bags",
    )
    raw_hits = concurrent._ingest(db, inputs["base_scan"], checks, progress)
    concurrent._factor(db)
    for name in ("query_taxa", "query_presence", "norm_taxa", "norm_presence", "groups", "population_norms"):
        db.execute(f"ALTER TABLE {name} RENAME TO baseline_{name}")
    for suffix, value, datatype in (("taxa", "taxid", "BIGINT"), ("presence", "reference", "VARCHAR")):
        db.execute(f"CREATE TABLE expanded_norm_{suffix}(norm VARCHAR,depth INTEGER,{value} {datatype})")
        db.execute(f"CREATE TABLE expanded_bag_{suffix}(query_id BIGINT,depth INTEGER,{value} {datatype})")
    db.execute("CREATE TABLE observed_incomplete(source_id BIGINT,first_unsearchable_depth INTEGER)")
    db.execute("ALTER TABLE prepared.queries RENAME TO baseline_queries")
    return {"raw_hit_count": raw_hits}


def _import_group(db: duckdb.DuckDBPyConnection, group: dict, progress: queries._Progress) -> None:
    """Read each SQLite query once, validating the public scan fingerprint in flight."""
    db.register("_batch", pa.Table.from_batches([], schema=_QUERY_SCHEMA))
    db.execute("CREATE TABLE prepared.queries AS SELECT * FROM _batch")
    digest = hashlib.sha256()
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    with closing(
        sqlite3.connect(Path(group["database"]["path"]).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as source:
        cursor = source.execute("SELECT query_id,kind,value,searchable FROM queries ORDER BY query_id")
        while rows := cursor.fetchmany(serial.BATCH_SIZE):
            for query_id, kind, value, searchable in rows:
                if (
                    type(query_id) is not int
                    or query_id < 1
                    or kind not in ("sequence", "bag")
                    or not isinstance(value, str)
                    or not value
                    or searchable not in (0, 1)
                ):
                    raise ValueError("Invalid expanded query row")
                digest.update(
                    json.dumps([query_id, kind, value, searchable], ensure_ascii=True, separators=(",", ":")).encode()
                )
                digest.update(b"\n")
                counts["total"] += 1
                counts[kind] += 1
                counts["searchable" if searchable else "unsearchable"] += 1
            db.register(
                "_batch",
                pa.Table.from_arrays(
                    [
                        pa.array([row[0] for row in rows], type=pa.int64()),
                        pa.array([row[1] for row in rows], type=pa.string()),
                        pa.array([row[3] for row in rows], type=pa.int64()),
                    ],
                    schema=_QUERY_SCHEMA,
                ),
            )
            db.execute("INSERT INTO prepared.queries SELECT * FROM _batch")
            progress.emit("Imported {:,} queries for group {}", counts["total"], group["group"])
    db.unregister("_batch")
    if {"sha256": digest.hexdigest(), "counts": counts} != group["query_coverage"]:
        raise ValueError("Expanded group query coverage changed")
    db.read_parquet(group["cached"]["path"]).create_view("cached")
    _reject(
        db,
        "SELECT 1 FROM cached c LEFT JOIN old_query_catalog q ON q.query_id=c.old_query_id "
        "WHERE c.expanded_query_id IS NULL OR c.old_query_id IS NULL OR q.query_id IS NULL OR q.searchable<>1 LIMIT 1",
        "Cached alias does not point to a searchable baseline query",
    )
    db.execute(
        "CREATE VIEW group_aliases AS SELECT query_id,kind,searchable FROM prepared.queries UNION ALL "
        "SELECT c.expanded_query_id,q.kind,1 FROM cached c JOIN old_query_catalog q ON q.query_id=c.old_query_id"
    )
    _reject(
        db,
        f"SELECT 1 FROM group_aliases a LEFT JOIN sources s ON s.source_id=(a.query_id >> 32) "
        f"WHERE s.source_id IS NULL OR a.query_id<=0 OR a.kind<>s.kind "
        f"OR ((s.source_id-1)%{int(group['_query_groups'])})<>{int(group['group'])} "
        "OR ((a.query_id >> 30)&3) NOT BETWEEN 1 AND 3 "
        "OR (a.kind='sequence' AND (((a.query_id >> 30)&3)<2 OR a.searchable<>1)) LIMIT 1",
        "Expanded alias has invalid source/kind/depth/group encoding",
    )
    _reject(
        db,
        "SELECT query_id FROM group_aliases GROUP BY query_id HAVING count(*)<>1 LIMIT 1",
        "Expanded query ID is duplicated across generated/cached routes",
    )
    _reject(
        db,
        "SELECT query_id >> 30 FROM group_aliases GROUP BY query_id >> 30 "
        "HAVING min(query_id&1073741823)<>0 OR max(query_id&1073741823)<>count(*)-1 LIMIT 1",
        "Expanded source/depth ordinal coverage is not contiguous",
    )
    observed = dict.fromkeys(_COUNT_KEYS, 0)
    observed["by_depth"] = {str(depth): dict.fromkeys(_COUNT_KEYS, 0) for depth in (1, 2, 3)}
    for kind, searchable, depth, count in db.execute(
        "SELECT kind,searchable,(query_id >> 30)&3,count(*) FROM group_aliases GROUP BY 1,2,3"
    ).fetchall():
        for target in (observed, observed["by_depth"][str(depth)]):
            target["total"] += count
            target[kind] += count
            target["searchable" if searchable else "unsearchable"] += count
    if observed != group["generated_counts"]:
        raise ValueError("Expanded generated alias census differs from preparation")
    db.execute(
        "INSERT INTO observed_incomplete SELECT query_id >> 32,min((query_id >> 30)&3) "
        "FROM prepared.queries WHERE searchable=0 GROUP BY 1"
    )


def _project(db: duckdb.DuckDBPyConnection) -> None:
    for suffix, value in (("taxa", "taxid"), ("presence", "reference")):
        db.execute(
            f"INSERT INTO expanded_norm_{suffix} SELECT DISTINCT s.value,(e.query_id >> 30)&3,e.{value} "
            f"FROM query_{suffix} e JOIN sources s ON s.source_id=(e.query_id >> 32) WHERE s.kind='sequence'"
        )
        db.execute(
            f"INSERT INTO expanded_bag_{suffix} SELECT DISTINCT s.original_bag_query_id,(e.query_id >> 30)&3,e.{value} "
            f"FROM query_{suffix} e JOIN sources s ON s.source_id=(e.query_id >> 32) WHERE s.kind='bag'"
        )


def _group(
    db: duckdb.DuckDBPyConnection, group: dict, scan: dict, checks: serial._Identities, progress: queries._Progress
) -> dict:
    _import_group(db, group, progress)
    raw_hits = concurrent._ingest(db, scan, checks, progress)
    _project(db)
    for suffix, value in (("taxa", "taxid"), ("presence", "reference")):
        db.execute(f"DROP TABLE query_{suffix}")
        db.execute(
            f"CREATE VIEW query_{suffix} AS SELECT c.expanded_query_id query_id,b.{value} "
            f"FROM cached c JOIN baseline_query_{suffix} b ON b.query_id=c.old_query_id"
        )
    _project(db)
    for name in ("query_taxa", "query_presence", "group_aliases", "cached"):
        db.execute(f"DROP VIEW {name}")
    db.execute("DROP TABLE prepared.queries")
    return {
        "raw_hit_count": raw_hits,
        "cached_aliases": group["cached_rows"],
        "generated_counts": group["generated_counts"],
    }


def _set_depth(db: duckdb.DuckDBPyConnection, depth: int) -> None:
    for suffix in ("taxa", "presence"):
        for level, key in (("norm", "norm"), ("query", "query_id")):
            expanded = "norm" if level == "norm" else "bag"
            value = "taxid" if suffix == "taxa" else "reference"
            db.execute(
                f"CREATE OR REPLACE VIEW {level}_{suffix} AS SELECT * FROM baseline_{level}_{suffix} UNION "
                f"SELECT {key},{value} FROM expanded_{expanded}_{suffix} WHERE depth<={int(depth)}"
            )
    db.execute(f"""CREATE OR REPLACE VIEW groups AS
        SELECT g.group_id,g.form_id,g.bag_key,
               CASE WHEN c.first_unsearchable_depth BETWEEN 1 AND {int(depth)}
                    THEN 'unsearchable' ELSE g.bag_status END bag_status,g.norm
        FROM baseline_groups g LEFT JOIN sources s ON s.original_bag_query_id=g.bag_key
        LEFT JOIN bag_completeness c USING(source_id)""")
    db.execute("""CREATE OR REPLACE VIEW population_norms AS
        SELECT p.norm,p.owner_count,p.catalogue,p.appended,
               p.search_complete AND NOT coalesce(i.incomplete,false) search_complete
        FROM baseline_population_norms p LEFT JOIN
          (SELECT norm,bool_or(bag_status='unsearchable') incomplete FROM groups GROUP BY norm) i USING(norm)""")


def _original_group_rows(db: duckdb.DuckDBPyConnection, attribution: Callable) -> Iterator[dict]:
    """Use existing attribution on effective completeness, then restore owner metadata."""
    rows = concurrent._Rows(db)
    originals = rows.execute("SELECT form_id,bag_key,bag_status FROM baseline_groups ORDER BY group_id")
    for result, original in zip(concurrent._group_rows(rows, attribution), originals, strict=True):
        if (result["form_id"], result["bag_key"]) != original[:2]:
            raise ValueError("Expanded grouping changed original form/bag ownership")
        result["bag_status"] = original[2]
        yield result


def _write_depth(  # noqa: PLR0913 -- shared scientific attribution inputs
    db: duckdb.DuckDBPyConnection,
    base: dict,
    depth: int,
    directory: Path,
    attribution: Callable,
    progress: queries._Progress,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    _set_depth(db, depth)
    rows = concurrent._Rows(db)
    groups_path = directory / "groups.parquet"
    db.execute("DROP VIEW IF EXISTS group_outcomes")
    serial._write_rows(
        groups_path, concurrent.GROUP_SCHEMA, _original_group_rows(db, attribution), progress.emit, "owner groups"
    )
    db.read_parquet(str(groups_path)).create_view("group_outcomes")
    owner_summary, peptide_summary = Counter(), Counter()
    counts = {}
    for name, schema, stream, label, summary in (
        ("owner_outcomes.parquet", serial.OWNER_SCHEMA, serial._owner_rows(rows), "owners", owner_summary),
        (
            "peptide_maps.parquet",
            serial.PEPTIDE_SCHEMA,
            serial._peptide_rows(rows, attribution),
            "peptides",
            peptide_summary,
        ),
        ("memberships.parquet", serial.MEMBERSHIP_SCHEMA, serial._membership_rows(rows), "memberships", None),
    ):
        temporary = directory / (name + ".partial")
        counts[label] = serial._write_rows(temporary, schema, stream, progress.emit, label, summary)
        temporary.replace(directory / name)
    if counts["owners"] != base["population"]["owners"] or counts["peptides"] != base["population"]["norms"]:
        raise ValueError("Expanded reduction lost owners or peptide denominators")
    db.execute("DROP VIEW group_outcomes")
    groups_path.unlink()
    return {
        **counts,
        "depth": depth,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
        "search_complete": not peptide_summary.get("search_complete:false", 0),
        "files": {name: runner.identity(directory / name) for name in concurrent.OUTPUT_NAMES},
    }


def _records(db: duckdb.DuckDBPyConnection, sql: str) -> list[dict]:
    cursor = db.execute(sql)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def _compare(db: duckdb.DuckDBPyConnection, before: dict, after: dict) -> dict:
    result = {}
    for population, filename, key, metadata in (
        ("owners", "owner_outcomes.parquet", "owner_id", serial.OWNER_SCHEMA.names[:8]),
        ("peptides", "peptide_maps.parquet", "norm", serial.PEPTIDE_SCHEMA.names[:4]),
    ):
        db.read_parquet(before["files"][filename]["path"]).create_view("comparison_before", replace=True)
        db.read_parquet(after["files"][filename]["path"]).create_view("comparison_after", replace=True)
        columns = ",".join(metadata)
        _reject(
            db,
            f"(SELECT {columns} FROM comparison_before EXCEPT ALL SELECT {columns} FROM comparison_after) "
            f"UNION ALL (SELECT {columns} FROM comparison_after EXCEPT ALL SELECT {columns} FROM comparison_before) LIMIT 1",
            "Expanded output changed original ownership or cohort denominators",
        )
        for table in ("comparison_before", "comparison_after"):
            _reject(
                db,
                f"SELECT {key} FROM {table} GROUP BY {key} HAVING count(*)<>1 LIMIT 1",
                "Duplicate output population key",
            )
        join = f"FROM comparison_before b JOIN comparison_after a USING({key})"
        _reject(
            db,
            f"SELECT 1 {join} WHERE (b.uniref_hit AND NOT a.uniref_hit) "
            "OR (b.uhgp90_hit AND NOT a.uhgp90_hit) OR (b.host_crap_present AND NOT a.host_crap_present) "
            "OR (NOT b.search_complete AND a.search_complete) LIMIT 1",
            "Expanded evidence/completeness is not monotonic",
        )
        metrics = {
            "uniref_rescues": "NOT b.uniref_hit AND a.uniref_hit",
            "fully_resolved_uniref_rescues": "NOT b.uniref_hit AND a.uniref_hit AND a.search_complete AND a.taxonomy_complete",
            "incomplete_uniref_rescues": "NOT b.uniref_hit AND a.uniref_hit AND NOT (a.search_complete AND a.taxonomy_complete)",
            "search_incomplete_uniref_rescues": "NOT b.uniref_hit AND a.uniref_hit AND NOT a.search_complete",
            "taxonomy_incomplete_uniref_rescues": "NOT b.uniref_hit AND a.uniref_hit AND NOT a.taxonomy_complete",
            "uhgp90_rescues": "NOT b.uhgp90_hit AND a.uhgp90_hit",
            "host_crap_gains": "NOT b.host_crap_present AND a.host_crap_present",
            "known_hit_lca_changed": "b.known_hit_lca IS DISTINCT FROM a.known_hit_lca",
            "all_hit_lca_changed": "b.all_hit_lca IS DISTINCT FROM a.all_hit_lca",
            "search_became_incomplete": "b.search_complete AND NOT a.search_complete",
            "fully_resolved_after": "a.search_complete AND a.taxonomy_complete",
            "incomplete_after": "NOT (a.search_complete AND a.taxonomy_complete)",
        }
        aggregates = ",".join(f"count(*) FILTER(WHERE {condition}) {name}" for name, condition in metrics.items())
        summary = _records(db, f'SELECT count(*) AS "rows",{aggregates} {join}')[0]
        transitions = ("status", "known_hit_rank", "all_hit_rank")
        for field in transitions:
            summary[f"{field}_transitions"] = _records(
                db,
                f'SELECT b.{field} AS "before",a.{field} AS "after",'
                "b.search_complete before_search_complete,a.search_complete after_search_complete,"
                'b.taxonomy_complete before_taxonomy_complete,a.taxonomy_complete after_taxonomy_complete,count(*) AS "rows" '
                f"{join} GROUP BY 1,2,3,4,5,6 ORDER BY 1 NULLS FIRST,2 NULLS FIRST,3,4,5,6",
            )
        result[population] = summary
    db.read_parquet(before["files"]["memberships.parquet"]["path"]).create_view("members_before", replace=True)
    db.read_parquet(after["files"]["memberships.parquet"]["path"]).create_view("members_after", replace=True)
    _reject(
        db,
        "(SELECT * FROM members_before EXCEPT ALL SELECT * FROM members_after) UNION ALL "
        "(SELECT * FROM members_after EXCEPT ALL SELECT * FROM members_before) LIMIT 1",
        "Expanded membership population changed",
    )
    return result


def _stage(
    db: duckdb.DuckDBPyConnection,
    name: str,
    execute: Callable[[], dict],
    progress: queries._Progress,
    *,
    transaction: bool = True,
) -> dict:
    existing = db.execute("SELECT report FROM reduction_stages WHERE stage=?", [name]).fetchone()
    if existing is not None:
        return json.loads(existing[0])
    with progress.blocking(f"expanded reduction {name}"):
        if transaction:
            db.execute("BEGIN TRANSACTION")
        try:
            result = execute()
            db.execute("INSERT INTO reduction_stages VALUES (?,?)", [name, runner.compact(result)])
            if transaction:
                db.execute("COMMIT")
        except BaseException:
            if transaction:
                db.execute("ROLLBACK")
            raise
    return result


def reduce(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- resumable scientific reduction stages
    prepared: Path,
    scan_output: Path,
    output: Path,
    scratch_root: Path,
    threads: int,
    memory_gb: int,
    progress_seconds: float = 60,
) -> dict:
    """Publish both full-cohort expanded depths and baseline/depth transition counts.

    Parameters
    ----------
    prepared : pathlib.Path
        Complete expanded preparation directory or its ``PREPARATION.json``.
        The manifest binds the immutable baseline ownership graph and scan.
    scan_output : pathlib.Path
        Complete expanded scan directory or its ``SCAN.json``, including every
        query group and the full baseline reference partition geometry.
    output : pathlib.Path
        New durable output directory, or this reducer's input-bound checkpoint
        directory when resuming. Historical outputs are never overwritten.
    scratch_root : pathlib.Path
        Writable storage for transactional DuckDB checkpoints and spill files.
        Use the same location when resuming an interrupted reduction.
    threads : int
        Positive native SQL thread count within the allocated CPU affinity.
    memory_gb : int
        Positive DuckDB memory limit in GB; taxonomy requires additional memory.
    progress_seconds : float, default=60
        Positive finite interval between lightweight progress heartbeats.

    Returns
    -------
    dict
        Published ``expanded_package_reduction/v1`` manifest binding depth-two
        and depth-three owner, peptide and membership outputs, cohort counts,
        completeness summaries and the baseline/depth comparison manifest.

    Notes
    -----
    Scratch checkpoints are transactionally resumable, bound to all stage inputs
    and reducer producers. A completed output is verified and returned unchanged.
    DuckDB uses the requested native thread/memory limits and spills to scratch;
    taxonomy resolution additionally needs its existing in-memory taxonomy cache.
    """
    progress = queries._Progress(progress_seconds)
    topology = scanner._topology(threads)
    if memory_gb < 1:
        raise ValueError("memory_gb must be positive")
    checks = serial._Identities()
    producers = {
        name: runner.identity(path)
        for name, path in {
            "expanded_reducer": __file__,
            "concurrent_reducer": concurrent.__file__,
            "scientific_helpers": serial.__file__,
            "taxonomy": serial.taxonomy_resolver.__code__.co_filename,
        }.items()
    }
    for record in producers.values():
        checks.check(record, digest=True)
    with progress.blocking("validating frozen expanded inputs"):
        inputs = _validate(Path(prepared), Path(scan_output), checks, progress)
    output, scratch_root = Path(output).resolve(), Path(scratch_root).resolve()
    binding = {
        "schema": "expanded_package_reduction_work/v1",
        "preparation": inputs["prepared_identity"],
        "scan": inputs["scan_identity"],
        "producers": producers,
        "output": str(output),
    }
    work_path = output / "REDUCTION_WORK.json"
    completed_path = output / "REDUCTION.json"
    if completed_path.exists():
        report = runner.read_json(completed_path)
        if (
            report.get("complete") is not True
            or report.get("schema") != "expanded_package_reduction/v1"
            or any(report.get(key) != binding[key] for key in ("preparation", "scan", "producers"))
        ):
            raise ValueError("Completed expanded reduction has different frozen inputs")
        for depth in report["depths"].values():
            for record in depth["files"].values():
                checks.check(record, digest=True)
        checks.check(report["comparison"], digest=True)
        checks.recheck()
        return report
    if output.exists() and not work_path.exists():
        raise ValueError("Expanded reduction requires a new output directory or its own bound checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = scratch_root / ("expanded-reduction-" + hashlib.sha256(str(output).encode()).hexdigest()[:20])
    if work_path.exists():
        committed = runner.read_json(work_path)
        if committed != {**binding, "scratch": str(scratch)}:
            raise ValueError("Expanded reduction checkpoint input/scratch binding changed")
    else:
        if scratch.exists():
            raise ValueError("Refusing unrelated expanded reduction scratch directory")
        scratch.mkdir()
        runner.write_json(work_path, {**binding, "scratch": str(scratch)})
    old_affinity, old_temp = os.sched_getaffinity(0), os.environ.get("SQLITE_TMPDIR")
    started = time.monotonic()
    try:
        os.sched_setaffinity(0, set(topology["worker_cpus"]))
        os.environ["SQLITE_TMPDIR"] = str(scratch)
        with concurrent._connect(scratch, threads, memory_gb) as db:
            db.execute("CREATE TABLE IF NOT EXISTS reduction_stages(stage VARCHAR PRIMARY KEY,report VARCHAR)")
            baseline_ingest = _stage(db, "baseline_ingest", lambda: _baseline(db, inputs, checks, progress), progress)
            group_results = []
            for group, group_scan in inputs["groups"]:
                bound = {**group, "_query_groups": inputs["preparation"]["query_groups"]}
                group_results.append(
                    _stage(
                        db,
                        f"group_{group['group']}",
                        lambda bound=bound, group_scan=group_scan: _group(db, bound, group_scan, checks, progress),
                        progress,
                    )
                )
            _reject(
                db,
                "SELECT 1 FROM bag_completeness b LEFT JOIN observed_incomplete o USING(source_id) "
                "WHERE b.first_unsearchable_depth<>coalesce(o.first_unsearchable_depth,0) LIMIT 1",
                "Expanded unsearchable variants disagree with committed completeness metadata",
            )
            generated = {key: sum(g["generated_counts"][key] for g in group_results) for key in _COUNT_KEYS}
            generated["by_depth"] = {
                str(depth): {
                    key: sum(g["generated_counts"]["by_depth"][str(depth)][key] for g in group_results)
                    for key in _COUNT_KEYS
                }
                for depth in (1, 2, 3)
            }
            if generated != inputs["preparation"]["generated_counts"]:
                raise ValueError("Expanded total generated census mismatch")
            with progress.blocking("loading unchanged taxonomy attribution"):
                attribution = serial.taxonomy_resolver(inputs["base"])
            results = {}
            for depth in (0, 2, 3):
                directory = scratch / "baseline" if depth == 0 else output / f"depth{depth}"
                stage = f"attribution_depth{depth}"
                # Existing row consumers open independent read cursors, which must
                # see these committed views; files publish atomically before the
                # stage marker is inserted and can be rewritten after interruption.
                results[depth] = _stage(
                    db,
                    stage,
                    lambda depth=depth, directory=directory: _write_depth(
                        db, inputs["base"], depth, directory, attribution, progress
                    ),
                    progress,
                    transaction=False,
                )
                for record in results[depth]["files"].values():
                    checks.check(record, digest=True)
            with progress.blocking("comparing complete cohort outcomes"):
                comparison = {
                    "schema": "expanded_package_comparison/v1",
                    "complete": True,
                    "scientific_model": MODEL,
                    "policy": POLICY,
                    "preparation": inputs["prepared_identity"],
                    "scan": inputs["scan_identity"],
                    "source_preparation": inputs["preparation"]["source_preparation"],
                    "source_scan": inputs["preparation"]["source_scan"],
                    "population": inputs["base"]["population"],
                    "baseline": {k: v for k, v in results[0].items() if k != "files"},
                    "fully_resolved_definition": "search_complete AND taxonomy_complete; a rescue additionally requires a new positive UniRef hit",
                    "baseline_to_depth2": _compare(db, results[0], results[2]),
                    "baseline_to_depth3": _compare(db, results[0], results[3]),
                    "depth2_to_depth3": _compare(db, results[2], results[3]),
                    "producers": producers,
                }
            checks.recheck()
            runner.write_json(output / "COMPARE.json", comparison)
            report = {
                "schema": "expanded_package_reduction/v1",
                "complete": True,
                "execution_complete": True,
                "scientific_model": MODEL,
                "policy": POLICY,
                "preparation": inputs["prepared_identity"],
                "scan": inputs["scan_identity"],
                "source_preparation": inputs["preparation"]["source_preparation"],
                "source_scan": inputs["preparation"]["source_scan"],
                "population": inputs["base"]["population"],
                "references": inputs["base"]["references"],
                "auxiliary_taxonomy": inputs["base"]["auxiliary_taxonomy"],
                "depths": {f"depth{depth}": results[depth] for depth in (2, 3)},
                "baseline_raw_hit_count": baseline_ingest["raw_hit_count"],
                "expanded_raw_hit_count": sum(g["raw_hit_count"] for g in group_results),
                "cached_aliases": sum(g["cached_aliases"] for g in group_results),
                "generated_counts": generated,
                "search_complete": all(results[d]["search_complete"] for d in (2, 3)),
                "raw_shards_retained": True,
                "comparison": runner.identity(output / "COMPARE.json"),
                "producers": producers,
                "execution": {
                    "threads": threads,
                    "memory_gb": memory_gb,
                    "duckdb_version": duckdb.__version__,
                    "elapsed_seconds": time.monotonic() - started,
                    "job_id": os.environ.get("SLURM_JOB_ID"),
                },
            }
            runner.write_json(completed_path, report)
    finally:
        os.sched_setaffinity(0, old_affinity)
        if old_temp is None:
            os.environ.pop("SQLITE_TMPDIR", None)
        else:
            os.environ["SQLITE_TMPDIR"] = old_temp
    # Only scratch owned by this committed reduction is removed; raw inputs are immutable.
    shutil.rmtree(scratch)
    progress.emit(
        "Published expanded depth2/depth3 attribution for {:,} owners",
        inputs["base"]["population"]["owners"],
        stage=True,
    )
    return report
