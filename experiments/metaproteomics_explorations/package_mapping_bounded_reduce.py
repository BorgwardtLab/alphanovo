"""Reduce bounded finite-query hits using observation-specific native precursor windows.

Structural candidate evidence is never an assignment. Only a compatible owner
route can project it; acetyl-required routes use a separate, record-verified
protein-terminal channel. All accepted observations survive the final left merge.
"""

# All interpolated SQL identifiers are internal constants, not user input.
# ruff: noqa: S608

import hashlib
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import package_mapping_bounded_precursor as precursor
from experiments.metaproteomics_explorations import package_mapping_bounded_rules as rules
from experiments.metaproteomics_explorations import package_mapping_expanded as legacy_scan
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as expanded_prepare
from experiments.metaproteomics_explorations import package_mapping_expanded_reduce as expanded
from experiments.metaproteomics_explorations import package_mapping_expanded_rules as legacy_rules
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations.package_mapping_bounded_rules import MODEL, POLICY
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
_QUERY_SCHEMA = pa.schema(
    [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.int64())]
)
_MASS_SCHEMA = pa.schema([("query_id", pa.int64()), ("mass", pa.int64()), ("route", pa.int32())])


def _producers() -> dict:
    return {
        name: runner.identity(module.__file__)
        for name, module in (
            ("bounded_precursor", precursor),
            ("bounded_rules", rules),
            ("legacy_candidate_scanner", legacy_scan),
            ("baseline_ancestry", expanded_prepare),
            ("checkpoint_helpers", expanded),
            ("scientific_helpers", serial),
            ("sql_helpers", concurrent),
            ("native_mass_and_taxonomy", runner),
        )
    } | {"bounded_reducer": runner.identity(__file__)}


def _validate_legacy(shard: dict, group: dict, preparation: dict, base_scan: dict, checks: serial._Identities) -> None:
    """Check the original native candidate population, not its old assignments."""
    certificate = shard["candidate_reuse"]
    legacy_work = runner.read_json(checks.check(certificate["work"], digest=True))
    if (
        hashlib.sha256(runner.compact(legacy_work).encode()).hexdigest() != certificate["work_sha256"]
        or legacy_work.get("engine") != legacy_scan.ENGINE
        or legacy_work.get("scientific_model") != legacy_rules.MODEL
        or legacy_work.get("policy") != legacy_rules.POLICY
        or legacy_work.get("producers") != legacy_scan._producer_identities()
        or certificate["legacy_query_coverage"] != legacy_work["query_coverage"]
        or certificate["bounded_query_coverage"] != group["query_coverage"]
        or certificate["query_filter"] != shard["query_filter"]
        or legacy_work["database"] != group["legacy_database"]
        or legacy_work["preparation"] != preparation["legacy_preparation"]
        or legacy_work["group"] != group["legacy_group"]
        or legacy_work["references"] != preparation["references"]
        or any(legacy_work[key] != base_scan[key] for key in ("partitions", "partition_counts", "chunk_residues"))
        or shard["query_visits"] != shard["chunks"] * legacy_work["query_coverage"]["counts"]["searchable"]
    ):
        raise ValueError("Reused candidate shard changed its original native population or geometry")
    expanded._producers(legacy_work, checks)
    legacy = runner.read_json(checks.check(preparation["legacy_preparation"], digest=True))
    original_group = legacy["groups"][group["legacy_group"]]
    if (
        original_group["database"] != group["legacy_database"]
        or original_group["query_coverage"] != certificate["legacy_query_coverage"]
    ):
        raise ValueError("Reused candidate shard is not bound to the legacy preparation group")


def _validate(  # noqa: C901, PLR0912, PLR0915 -- exhaustive frozen population and partition proof
    prepared: Path,
    scan_output: Path,
    checks: serial._Identities,
) -> dict:
    """Validate complete candidate coverage without importing legacy assignments."""
    prepared_path = serial._manifest_path(prepared, "PREPARATION.json").resolve()
    scan_path = serial._manifest_path(scan_output, "SCAN.json").resolve()
    preparation, scan = runner.read_json(prepared_path), runner.read_json(scan_path)
    prepared_identity, scan_identity = runner.identity(prepared_path), runner.identity(scan_path)
    for manifest, schema in (
        (preparation, "bounded_package_preparation/v1"),
        (scan, "bounded_package_scan/v1"),
    ):
        if manifest.get("schema") != schema or manifest.get("complete") is not True:
            raise ValueError(f"Incomplete or incompatible bounded stage: {schema}")
        if manifest.get("scientific_model") != MODEL or manifest.get("policy") != POLICY:
            raise ValueError("Bounded scientific policy/model mismatch")
        expanded._producers(manifest, checks)
    if scan.get("preparation") != prepared_identity:
        raise ValueError("Bounded scan preparation identity mismatch")
    checks.check(prepared_identity)
    checks.check(scan_identity)
    base, base_scan, base_identity, base_scan_identity = serial._validate_manifests(
        checks.check(preparation["source_preparation"], digest=True),
        checks.check(preparation["source_scan"], digest=True),
        checks,
    )
    if (base_identity, base_scan_identity) != (preparation["source_preparation"], preparation["source_scan"]):
        raise ValueError("Bounded preparation changed baseline identities")
    expanded_prepare._validate_source_ancestry(base, base_scan, base_identity, checks)
    for field in ("references", "auxiliary_taxonomy", "population"):
        if preparation.get(field) != base[field]:
            raise ValueError(f"Bounded preparation changed baseline {field}")
    if scan.get("references") != base["references"] or preparation.get("source_database") != base["database"]:
        raise ValueError("Bounded references or baseline ownership database changed")
    database = checks.check(base["database"], digest=True)
    if preparation.get("original_query_coverage") != base_scan["query_coverage"]:
        raise ValueError("Bounded baseline query coverage changed")
    if scanner.query_coverage(database) != base_scan["query_coverage"]:
        raise ValueError("Baseline database does not match candidate query coverage")
    with closing(sqlite3.connect(":memory:", uri=True)) as source:
        source.execute("ATTACH DATABASE ? AS prepared", (database.as_uri() + "?mode=ro&immutable=1",))
        serial._validate_prepared_database(source, base, checks)
    old = runner.read_json(checks.check(preparation["source_reduction"], digest=True))
    if (
        old.get("complete") is not True
        or old.get("preparation") != base_identity
        or old.get("scan") != base_scan_identity
    ):
        raise ValueError("Historical reduction does not bind the complete baseline")
    expanded._producers(old, checks)
    for field in ("sources", "baseline_queries", "bag_completeness"):
        checks.check(preparation[field], digest=True)
    groups = {group["group"]: group for group in preparation["groups"]}
    expected = preparation["query_groups"]
    if len(groups) != len(preparation["groups"]) or set(groups) != set(range(expected)):
        raise ValueError("Bounded preparation group coverage is incomplete")
    scanned = {group["group"]: group for group in scan["groups"]}
    if len(scanned) != len(scan["groups"]) or set(scanned) != set(groups) or scan.get("expected_groups") != expected:
        raise ValueError("Bounded scan group coverage is incomplete")
    pairs = []
    for index, group in sorted(groups.items()):
        checks.check(group["database"], digest=True)
        checks.check(group["cached"], digest=True)
        group_scan = runner.read_json(checks.check(scanned[index]["scan"], digest=True))
        if (
            group_scan.get("complete") is not True
            or group_scan.get("group") != index
            or group_scan.get("kind") != group["kind"]
            or group_scan.get("database") != group["database"]
            or group_scan.get("query_coverage") != group["query_coverage"]
            or group_scan.get("preparation") != prepared_identity
            or group_scan.get("policy") != POLICY
            or group_scan.get("scientific_model") != MODEL
        ):
            raise ValueError(f"Incompatible bounded group scan {index}")
        expanded._producers(group_scan, checks)
        work = runner.read_json(checks.check(scanned[index]["work"], digest=True))
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        if group_scan.get("work_sha256") != digest or any(
            group_scan.get(key) != value for key, value in work.items() if key != "schema"
        ):
            raise ValueError("Bounded scan changed its committed work bindings")
        reuse = runner.read_json(checks.check(group_scan["reuse"], digest=True))
        if reuse.get("work_sha256") != digest:
            raise ValueError("Candidate reuse belongs to another bounded query population")
        reused = {(s["reference"], s["partition"]): s for s in reuse["shards"]}
        if len(reused) != len(reuse["shards"]):
            raise ValueError("Duplicate committed reusable candidate partition")
        counts = group_scan.get("partition_counts", {})
        if counts != base_scan["partition_counts"] or any(
            group_scan.get(key) != base_scan[key] for key in ("partitions", "chunk_residues")
        ):
            raise ValueError("Bounded reference geometry differs from its frozen baseline")
        grid = {(reference, partition) for reference, count in counts.items() for partition in range(count)}
        seen, seen_reused = set(), set()
        for shard in group_scan["shards"]:
            key = (shard["reference"], shard["partition"])
            if key not in grid or key in seen or shard.get("queries_consumed") is not True:
                raise ValueError("Duplicate, missing or incomplete bounded scan partition")
            seen.add(key)
            selected = shard.get("query_filter")
            if selected is not None:
                if (
                    group["kind"] != "sequence"
                    or selected != {"depth": 2, "max_source_id": preparation["source_counts"]["sequence"]}
                    or reused.get(key) != shard
                    or shard.get("candidate_reuse") != reuse["certificate"]
                ):
                    raise ValueError("Legacy candidate shard has an invalid bounded query filter or certificate")
                if not seen_reused:
                    _validate_legacy(shard, group, preparation, base_scan, checks)
                if (
                    shard["query_visits"]
                    != shard["chunks"] * reuse["certificate"]["legacy_query_coverage"]["counts"]["searchable"]
                ):
                    raise ValueError("Reused partition did not consume every original candidate query")
                seen_reused.add(key)
            elif shard["query_visits"] != shard["chunks"] * group["query_coverage"]["counts"]["searchable"]:
                raise ValueError("Fresh bounded partition did not consume every delta query")
            checks.check(shard["output"], digest=True)
        if seen_reused != set(reused):
            raise ValueError("Committed reusable candidate coverage is absent from the scan")
        zero = group["query_coverage"]["counts"]["searchable"] == 0
        if group_scan.get("zero_searchable_queries") is not zero or group_scan.get("expected_partitions") != len(grid):
            raise ValueError("Bounded query/grid coverage census changed")
        if not zero and seen != grid:
            raise ValueError("Bounded group is missing reference partitions")
        if zero and seen:
            raise ValueError("Zero-searchable bounded group unexpectedly has raw candidate shards")
        pairs.append((group, group_scan))
    return {
        "preparation": preparation,
        "scan": scan,
        "prepared_identity": prepared_identity,
        "scan_identity": scan_identity,
        "base": base,
        "base_scan": base_scan,
        "database": database,
        "groups": pairs,
    }


def _query_batches(db: duckdb.DuckDBPyConnection, sql: str, size: int) -> Iterator[pa.RecordBatch]:
    """Snapshot only matched rows before interleaving transactional SQL writes.

    A second DuckDB cursor cannot see this transaction's new tables, and a new
    query on the same cursor invalidates its unfinished Arrow stream. A bounded
    Parquet snapshot avoids both silent truncation and an in-memory all-hit map.
    """
    database = next(path for _, _, path in db.execute("PRAGMA database_list").fetchall() if path)
    with TemporaryDirectory(prefix="matched-rows-", dir=Path(database).parent) as scratch:
        path = Path(scratch) / "rows.parquet"
        expanded_prepare._copy(db, sql, path)
        with pq.ParquetFile(path) as parquet:
            yield from parquet.iter_batches(batch_size=size)


def _query_rows(db: duckdb.DuckDBPyConnection, sql: str) -> Iterator[tuple]:
    for batch in _query_batches(db, sql, serial.BATCH_SIZE):
        yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)


def _initialize(db: duckdb.DuckDBPyConnection, inputs: dict, windows: Path) -> dict:
    concurrent._load_prepared(db, inputs["database"])
    preparation = inputs["preparation"]
    db.execute("CREATE TABLE sources AS SELECT * FROM read_parquet(?)", [preparation["sources"]["path"]])
    db.execute(
        "CREATE TABLE bag_completeness AS SELECT * FROM read_parquet(?)", [preparation["bag_completeness"]["path"]]
    )
    db.execute("CREATE TABLE owner_windows AS SELECT * FROM read_parquet(?)", [str(windows)])
    expanded._reject(
        db, "SELECT owner_id FROM owner_windows GROUP BY owner_id HAVING count(*)<>1 LIMIT 1", "Duplicate owner windows"
    )
    expanded._reject(
        db,
        "SELECT 1 FROM prepared.owners o FULL JOIN owner_windows w USING(owner_id) "
        "WHERE o.owner_id IS NULL OR w.owner_id IS NULL LIMIT 1",
        "Native windows do not cover exactly the accepted owners",
    )
    expanded._reject(
        db,
        "SELECT 1 FROM owner_windows WHERE "
        + " OR ".join(f"lower{i} IS NULL OR upper{i} IS NULL OR lower{i}>upper{i}" for i in range(4))
        + " LIMIT 1",
        "Invalid native closed owner windows",
    )
    db.read_parquet(preparation["baseline_queries"]["path"]).create_view("baseline_catalog")
    db.execute("""CREATE TABLE expected_sources AS
        SELECT row_number() OVER(ORDER BY kind_order,norm,query_id)::BIGINT source_id,
               kind,value,query_id original_bag_query_id
        FROM (SELECT 0 kind_order,'sequence' kind,norm AS value,norm,NULL::BIGINT query_id
              FROM (SELECT DISTINCT norm FROM prepared.owners)
              UNION ALL SELECT 1,'bag',value,NULL,query_id FROM baseline_catalog WHERE kind='bag')""")
    expanded._reject(
        db,
        "(SELECT * FROM sources EXCEPT ALL SELECT * FROM expected_sources) UNION ALL "
        "(SELECT * FROM expected_sources EXCEPT ALL SELECT * FROM sources) LIMIT 1",
        "Bounded sources differ from the deterministic complete baseline population",
    )
    db.execute("DROP TABLE expected_sources")
    expanded._reject(
        db,
        "SELECT source_id FROM bag_completeness GROUP BY source_id HAVING count(*)<>1 LIMIT 1",
        "Duplicate bounded completeness source",
    )
    expanded._reject(
        db,
        "SELECT 1 FROM bag_completeness b FULL JOIN (SELECT * FROM sources WHERE kind='bag') s USING(source_id) "
        "WHERE b.source_id IS NULL OR s.source_id IS NULL OR b.first_unsearchable_depth IS NULL "
        "OR b.first_unsearchable_depth NOT BETWEEN 0 AND 2 LIMIT 1",
        "Bounded bag completeness does not cover exactly the original bags",
    )
    db.execute("""CREATE TABLE owner_completeness AS
        SELECT o.owner_id,(o.bag_status<>'unsearchable' AND coalesce(b.first_unsearchable_depth,0)=0) search_complete
        FROM prepared.owners o LEFT JOIN sources s ON s.original_bag_query_id=o.bag_query_id
        LEFT JOIN bag_completeness b USING(source_id);
        CREATE TABLE accepted_evidence(owner_id BIGINT,reference VARCHAR,taxid BIGINT);
        CREATE TABLE terminal_routes(query_id BIGINT,owner_id BIGINT);
    """)
    owners, norms = db.execute("SELECT count(*),count(DISTINCT norm) FROM prepared.owners").fetchone()
    if (owners, norms) != (inputs["base"]["population"]["owners"], inputs["base"]["population"]["norms"]):
        raise ValueError("Accepted owner/peptide cohort changed during import")
    return {"owners": owners, "norms": norms}


def _predicate(shard: dict, group: dict | None, preparation: dict) -> str:
    if shard.get("query_filter") is None:
        return "TRUE"
    if group is None or group["kind"] != "sequence":
        raise ValueError("Legacy query filtering is only valid for sequence groups")
    return (
        f"((query_id >> 30)&3)=2 AND (query_id >> 32) BETWEEN 1 AND {int(preparation['source_counts']['sequence'])} "
        f"AND (((query_id >> 32)-1)%{int(preparation['sequence_groups'])})={int(group['group'])}"
    )


def _candidate_evidence(  # noqa: PLR0913 -- separate immutable population and shard bindings
    db: duckdb.DuckDBPyConnection,
    scan: dict,
    group: dict | None,
    preparation: dict,
    checks: serial._Identities,
    progress: queries._Progress,
) -> dict:
    """Factor complete raw candidates while retaining their immutable shard locators."""
    db.execute("CREATE TABLE stage_evidence(query_id BIGINT,reference VARCHAR,taxid BIGINT)")
    raw_count, retained = 0, 0
    for shard in scan["shards"]:
        path = checks.check(shard["output"], digest=True)
        with pq.ParquetFile(path) as parquet:
            if (
                not parquet.schema_arrow.equals(scanner.HIT_SCHEMA, check_metadata=False)
                or parquet.metadata.num_rows != shard["hit_count"]
            ):
                raise ValueError(f"Raw candidate schema/count changed: {path}")
        reference = shard["reference"]
        if reference not in serial.REFERENCES:
            raise ValueError("Unexpected candidate reference")
        db.read_parquet(str(path)).create_view("raw_candidates", replace=True)
        expanded._reject(
            db,
            "SELECT 1 FROM raw_candidates WHERE query_id IS NULL OR protein_id IS NULL OR protein_id='' "
            "OR record_id IS NULL OR record_id='' OR header IS NULL OR header='' LIMIT 1",
            "Missing candidate query/protein provenance",
        )
        if reference == "uniref100":
            expanded._reject(
                db, "SELECT 1 FROM raw_candidates WHERE taxid IS NULL OR taxid<=0 LIMIT 1", "Invalid raw UniRef TaxID"
            )
        condition = _predicate(shard, group, preparation)
        db.execute(
            "INSERT INTO stage_evidence SELECT DISTINCT query_id,?,"
            + ("taxid" if reference == "uniref100" else "NULL::BIGINT")
            + f" FROM raw_candidates WHERE {condition}",
            [reference],
        )
        raw_count += shard["hit_count"]
        progress.emit("Factored {:,} raw candidate rows", raw_count)
    db.execute("DROP VIEW IF EXISTS raw_candidates")
    db.execute(
        "CREATE TABLE distinct_evidence AS SELECT DISTINCT * FROM stage_evidence; DROP TABLE stage_evidence; ALTER TABLE distinct_evidence RENAME TO stage_evidence"
    )
    retained = db.execute("SELECT count(*) FROM stage_evidence").fetchone()[0]
    return {"raw_hit_count": raw_count, "distinct_candidate_evidence": retained}


def _fetch_queries(db: duckdb.DuckDBPyConnection, path: Path, wanted_sql: str, target: str) -> None:
    """Fetch only matched query values through the native SQLite primary key."""
    db.register("_batch", pa.Table.from_batches([], schema=_QUERY_SCHEMA))
    db.execute(f"CREATE TABLE {target} AS SELECT * FROM _batch")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        source.execute("CREATE TEMP TABLE wanted(query_id INTEGER PRIMARY KEY)")
        for batch in _query_batches(db, wanted_sql, 4096):
            source.execute("DELETE FROM wanted")
            source.executemany("INSERT INTO wanted VALUES(?)", ((value,) for value in batch.column(0).to_pylist()))
            found = source.execute(
                "SELECT q.query_id,q.kind,q.value,q.searchable FROM wanted w CROSS JOIN queries q "
                "WHERE q.query_id=w.query_id ORDER BY q.query_id"
            ).fetchall()
            if len(found) != batch.num_rows or any(row[3] != 1 for row in found):
                raise ValueError("Unknown or unsearchable matched query ID")
            arrays = [pa.array([row[i] for row in found], type=field.type) for i, field in enumerate(_QUERY_SCHEMA)]
            db.register("_batch", pa.Table.from_arrays(arrays, schema=_QUERY_SCHEMA))
            db.execute(f"INSERT INTO {target} SELECT * FROM _batch")
    db.unregister("_batch")


def _matched_catalog(db: duckdb.DuckDBPyConnection, inputs: dict, group: dict | None) -> dict:
    database = inputs["database"] if group is None else Path(group["database"]["path"])
    _fetch_queries(db, database, "SELECT DISTINCT query_id FROM stage_evidence ORDER BY query_id", "matched_queries")
    if group is None:
        db.execute("CREATE TABLE baseline_evidence AS SELECT * FROM stage_evidence")
        return {"cached_hit_aliases": 0}
    db.execute("CREATE TABLE cached AS SELECT * FROM read_parquet(?)", [group["cached"]["path"]])
    if db.execute("SELECT count(*) FROM cached").fetchone()[0] != group["cached_rows"]:
        raise ValueError("Cached bounded alias census changed")
    expanded._reject(
        db,
        "SELECT expanded_query_id FROM cached GROUP BY expanded_query_id HAVING count(*)<>1 LIMIT 1",
        "Duplicate cached alias",
    )
    db.execute(
        "CREATE TABLE matched_cached AS SELECT c.* FROM cached c SEMI JOIN baseline_evidence b ON c.old_query_id=b.query_id"
    )
    _fetch_queries(
        db,
        inputs["database"],
        "SELECT DISTINCT old_query_id FROM matched_cached ORDER BY old_query_id",
        "cached_values",
    )
    db.execute(
        "INSERT INTO matched_queries SELECT c.expanded_query_id,q.kind,q.value,q.searchable FROM matched_cached c JOIN cached_values q ON q.query_id=c.old_query_id"
    )
    db.execute(
        "INSERT INTO stage_evidence SELECT c.expanded_query_id,b.reference,b.taxid FROM matched_cached c JOIN baseline_evidence b ON b.query_id=c.old_query_id"
    )
    preparation = inputs["preparation"]
    seq_groups, seq_sources = int(preparation["sequence_groups"]), int(preparation["source_counts"]["sequence"])
    group_expression = f"CASE WHEN s.kind='sequence' THEN ((s.source_id-1)%{seq_groups}) ELSE {seq_groups}+((s.source_id-{seq_sources}-1)%{int(preparation['bag_groups'])}) END"
    expanded._reject(
        db,
        "SELECT 1 FROM matched_queries q LEFT JOIN sources s ON s.source_id=(q.query_id >> 32) "
        f"WHERE s.source_id IS NULL OR q.kind<>s.kind OR ({group_expression})<>{int(group['group'])} "
        "OR ((q.query_id >> 30)&3) NOT BETWEEN 1 AND 2 "
        "OR (q.kind='sequence' AND ((q.query_id >> 30)&3)<>2) LIMIT 1",
        "Matched bounded alias has invalid generating source, group or depth",
    )
    expanded._reject(
        db,
        "SELECT query_id FROM matched_queries GROUP BY query_id HAVING count(*)<>1 LIMIT 1",
        "Cached/fresh alias coverage overlaps",
    )
    count = db.execute("SELECT count(*) FROM matched_cached").fetchone()[0]
    return {"cached_hit_aliases": count}


def _mass_routes(db: duckdb.DuckDBPyConnection, group: dict | None, progress: queries._Progress) -> dict:
    """Calculate exact native compatibility only after restricting to positive queries."""
    profile = runner.mass_profile()
    db.register("_batch", pa.Table.from_batches([], schema=_MASS_SCHEMA))
    db.execute("CREATE TABLE mass_options AS SELECT * FROM _batch")
    pending, count = [], 0
    for query_id, kind, value in _query_rows(db, "SELECT query_id,kind,value FROM matched_queries ORDER BY query_id"):
        unrestricted, acetylated = precursor.query_mass_options(kind, value, profile)
        pending.extend(
            (query_id, mass, route) for route, masses in ((1, unrestricted), (2, acetylated)) for mass in masses
        )
        count += 1
        if len(pending) >= serial.BATCH_SIZE:
            db.register("_batch", expanded_prepare._table(pending, _MASS_SCHEMA))
            db.execute("INSERT INTO mass_options SELECT * FROM _batch")
            pending.clear()
        progress.emit("Computed native mass options for {:,} matched queries", count)
    if pending:
        db.register("_batch", expanded_prepare._table(pending, _MASS_SCHEMA))
        db.execute("INSERT INTO mass_options SELECT * FROM _batch")
    db.unregister("_batch")
    if group is None:
        db.execute("""CREATE TABLE eligible_pairs AS
            SELECT q.query_id,o.owner_id FROM matched_queries q JOIN prepared.norm_queries n USING(query_id) JOIN prepared.owners o ON o.norm=n.norm
            UNION SELECT q.query_id,o.owner_id FROM matched_queries q JOIN prepared.form_queries f USING(query_id) JOIN prepared.owners o USING(form_id)
            UNION SELECT q.query_id,o.owner_id FROM matched_queries q JOIN prepared.owners o ON o.bag_query_id=q.query_id""")
    else:
        db.execute("""CREATE TABLE eligible_pairs AS
            SELECT q.query_id,o.owner_id FROM matched_queries q JOIN sources s ON s.source_id=(q.query_id >> 32)
            JOIN prepared.owners o ON o.norm=s.value WHERE s.kind='sequence'
            UNION SELECT q.query_id,o.owner_id FROM matched_queries q JOIN sources s ON s.source_id=(q.query_id >> 32)
            JOIN prepared.owners o ON o.bag_query_id=s.original_bag_query_id WHERE s.kind='bag'""")
    within = " OR ".join(f"m.mass BETWEEN w.lower{i} AND w.upper{i}" for i in range(4))
    db.execute(f"""CREATE TABLE compatible_routes AS
        SELECT p.query_id,p.owner_id,min(m.route)::INTEGER route FROM eligible_pairs p
        JOIN owner_windows w USING(owner_id) JOIN mass_options m USING(query_id)
        WHERE {within} GROUP BY p.query_id,p.owner_id""")
    db.execute("""INSERT INTO accepted_evidence
        SELECT DISTINCT r.owner_id,e.reference,e.taxid FROM compatible_routes r JOIN stage_evidence e USING(query_id) WHERE r.route=1;
        INSERT INTO terminal_routes SELECT query_id,owner_id FROM compatible_routes WHERE route=2;
        CREATE TABLE terminal_queries AS SELECT DISTINCT query_id FROM compatible_routes WHERE route=2;
    """)
    return {
        "matched_queries": count,
        "eligible_owner_query_pairs": db.execute("SELECT count(*) FROM eligible_pairs").fetchone()[0],
        "unrestricted_owner_routes": db.execute("SELECT count(*) FROM compatible_routes WHERE route=1").fetchone()[0],
        "acetyl_required_owner_routes": db.execute("SELECT count(*) FROM compatible_routes WHERE route=2").fetchone()[
            0
        ],
    }


def _spool_terminal(
    db: duckdb.DuckDBPyConnection,
    scan: dict,
    destination: Path,
    *,
    cached: bool,
) -> dict:
    """Retain genuine matching records only for queries with acetyl-required owners."""
    if db.execute("SELECT 1 FROM terminal_queries LIMIT 1").fetchone() is None:
        return {"rows": 0, "files": []}
    destination.mkdir(parents=True, exist_ok=True)
    if cached:
        db.execute(
            "CREATE VIEW spool_queries AS SELECT c.old_query_id raw_query_id,q.* FROM matched_cached c JOIN matched_queries q ON q.query_id=c.expanded_query_id JOIN terminal_queries t ON t.query_id=q.query_id"
        )
    else:
        db.execute(
            "CREATE VIEW spool_queries AS SELECT q.query_id raw_query_id,q.* FROM matched_queries q JOIN terminal_queries t USING(query_id)"
        )
    count = 0
    files = []
    for index, shard in enumerate(scan["shards"]):
        db.read_parquet(shard["output"]["path"]).create_view("spool_hits", replace=True)
        reference, partition = shard["reference"], shard["partition"]
        db.execute(
            """CREATE TEMP TABLE terminal_batch AS
            SELECT DISTINCT ?::VARCHAR AS reference,?::INTEGER AS "partition",?::INTEGER AS partitions,
                q.query_id,h.record_id,q.kind,q.value,h.taxid,h.protein_id,h.header
            FROM spool_hits h JOIN spool_queries q ON q.raw_query_id=h.query_id""",
            [reference, partition, scan["partition_counts"][reference]],
        )
        rows = db.execute("SELECT count(*) FROM terminal_batch").fetchone()[0]
        if rows:
            path = destination / f"{index:06d}.parquet"
            expanded_prepare._copy(db, "SELECT * FROM terminal_batch ORDER BY query_id,record_id", path)
            count += rows
            files.append(runner.identity(path))
        db.execute("DROP TABLE terminal_batch")
    db.execute("DROP VIEW spool_queries; DROP VIEW IF EXISTS spool_hits")
    return {"rows": count, "files": files}


def _candidate_stage(  # noqa: PLR0913 -- checkpoint stage retains explicit inputs and output
    db: duckdb.DuckDBPyConnection,
    inputs: dict,
    group: dict | None,
    scan: dict,
    checks: serial._Identities,
    progress: queries._Progress,
    candidates: Path,
) -> dict:
    report = _candidate_evidence(db, scan, group, inputs["preparation"], checks, progress)
    report.update(_matched_catalog(db, inputs, group))
    report.update(_mass_routes(db, group, progress))
    terminal_parts = [_spool_terminal(db, scan, candidates / "fresh", cached=False)]
    if group is not None:
        terminal_parts.append(_spool_terminal(db, inputs["base_scan"], candidates / "cached", cached=True))
        db.execute("DROP TABLE cached; DROP TABLE matched_cached; DROP TABLE cached_values")
    for name in (
        "stage_evidence",
        "matched_queries",
        "mass_options",
        "eligible_pairs",
        "compatible_routes",
        "terminal_queries",
    ):
        db.execute(f"DROP TABLE {name}")
    report["terminal_candidate_records"] = sum(part["rows"] for part in terminal_parts)
    report["terminal_candidate_files"] = [record for part in terminal_parts for record in part["files"]]
    return report


def _project_terminal(db: duckdb.DuckDBPyConnection, evidence: Path) -> dict:
    db.execute("CREATE TABLE terminal_evidence AS SELECT * FROM read_parquet(?)", [str(evidence)])
    expanded._reject(
        db,
        "SELECT 1 FROM terminal_evidence e ANTI JOIN terminal_routes r USING(query_id) LIMIT 1",
        "Unexpected verified terminal query",
    )
    db.execute(
        "INSERT INTO accepted_evidence SELECT DISTINCT r.owner_id,e.reference,e.taxid FROM terminal_routes r JOIN terminal_evidence e USING(query_id)"
    )
    return {"distinct_terminal_evidence": db.execute("SELECT count(*) FROM terminal_evidence").fetchone()[0]}


def _factor_outputs(db: duckdb.DuckDBPyConnection) -> dict:
    db.execute("""CREATE TABLE owner_taxa AS SELECT DISTINCT owner_id,taxid FROM accepted_evidence WHERE reference='uniref100';
        CREATE TABLE owner_presence AS SELECT DISTINCT owner_id,reference FROM accepted_evidence WHERE reference<>'uniref100';
        CREATE TABLE peptide_taxa AS SELECT DISTINCT o.norm,t.taxid FROM owner_taxa t JOIN prepared.owners o USING(owner_id);
        CREATE TABLE peptide_presence AS SELECT DISTINCT o.norm,p.reference FROM owner_presence p JOIN prepared.owners o USING(owner_id);
        CREATE TABLE population_norms AS SELECT o.norm,count(*) owner_count,bool_or(o.source='catalogue') catalogue,
            bool_or(o.source='appended') appended,bool_and(c.search_complete) search_complete
            FROM prepared.owners o JOIN owner_completeness c USING(owner_id) GROUP BY o.norm;
    """)
    return {
        "owner_taxa": db.execute("SELECT count(*) FROM owner_taxa").fetchone()[0],
        "owner_presence": db.execute("SELECT count(*) FROM owner_presence").fetchone()[0],
    }


def _outcome_rows(db: duckdb.DuckDBPyConnection, attribution: Callable, *, owners: bool) -> Iterator[dict]:
    """Merge bounded raw-taxon unions with the full accepted owner/peptide census."""
    level, key = ("owner", "owner_id") if owners else ("peptide", "norm")
    rows = concurrent._Rows(db)
    taxa = iter(groupby(rows.execute(f"SELECT {key},taxid FROM {level}_taxa ORDER BY 1,2"), key=lambda row: row[0]))
    presence = iter(
        groupby(rows.execute(f"SELECT {key},reference FROM {level}_presence ORDER BY 1,2"), key=lambda row: row[0])
    )
    next_taxa, next_presence = next(taxa, None), next(presence, None)
    if owners:
        names = serial.OWNER_SCHEMA.names[:8]
        population = rows.execute(
            "SELECT o.*,c.search_complete FROM prepared.owners o JOIN owner_completeness c USING(owner_id) ORDER BY o.owner_id"
        )
    else:
        names = serial.PEPTIDE_SCHEMA.names[:4]
        population = rows.execute(
            "SELECT norm,catalogue,appended,owner_count,search_complete FROM population_norms ORDER BY norm"
        )
    for values in population:
        identity, complete = values[0], values[-1]
        raw, references = [], set()
        if next_taxa is not None and next_taxa[0] == identity:
            raw = [row[1] for row in next_taxa[1]]
            next_taxa = next(taxa, None)
        if next_presence is not None and next_presence[0] == identity:
            references = {row[1] for row in next_presence[1]}
            next_presence = next(presence, None)
        yield dict(zip(names, values[:-1], strict=True)) | serial._outcome(
            attribution, raw, references, search_complete=complete
        )
    if next_taxa is not None or next_presence is not None:
        raise ValueError("Precursor-compatible evidence lies outside the accepted population")


def _write_outputs(db: duckdb.DuckDBPyConnection, base: dict, output: Path, progress: queries._Progress) -> dict:
    attribution = serial.taxonomy_resolver(base)
    reports, files = {}, {}
    for name, schema, rows in (
        ("owner_outcomes.parquet", serial.OWNER_SCHEMA, _outcome_rows(db, attribution, owners=True)),
        ("peptide_maps.parquet", serial.PEPTIDE_SCHEMA, _outcome_rows(db, attribution, owners=False)),
        ("memberships.parquet", serial.MEMBERSHIP_SCHEMA, serial._membership_rows(concurrent._Rows(db))),
    ):
        summary = Counter() if name != "memberships.parquet" else None
        target = output / name
        temporary = target.with_suffix(".partial")
        count = serial._write_rows(temporary, schema, rows, progress.emit, name, summary)
        temporary.replace(target)
        files[name] = runner.identity(target)
        reports[name] = {"rows": count, "summary": dict(summary or {})}
    if (
        reports["owner_outcomes.parquet"]["rows"] != base["population"]["owners"]
        or reports["peptide_maps.parquet"]["rows"] != base["population"]["norms"]
    ):
        raise ValueError("Bounded output lost accepted observations or peptides")
    return {"files": files, "outputs": reports}


def reduce(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- input-bound resumable stage orchestration
    prepared: Path,
    scan_output: Path,
    output: Path,
    workers: int,
    memory_gb: int,
    progress_seconds: float = 60,
) -> dict:
    """Publish all-hit mappings under the bounded rewrite and native precursor policy.

    Parameters
    ----------
    prepared, scan_output : pathlib.Path
        Complete bounded preparation and scan directories, or their manifests.
    output : pathlib.Path
        New output directory, or this reducer's input-bound checkpoint directory.
    workers, memory_gb : int
        Allocated native thread count and DuckDB memory cap. Terminal rereads use
        the same bounded allocation; taxonomy additionally retains its own cache.
    progress_seconds : float, default=60
        Interval between aggregate progress heartbeats.

    Returns
    -------
    dict
        Complete provenance, canonical output identities and per-stage census.

    Notes
    -----
    SQLite values and owner/query mass comparisons are restricted to positive
    structural queries. No legacy owner attribution is imported. Transactional
    checkpoints retain candidate stages; exact protein-terminal verification is
    performed once over the selected reference partitions across every group.
    """
    progress = queries._Progress(progress_seconds)
    topology = scanner._topology(workers)
    if memory_gb < 1:
        raise ValueError("memory_gb must be positive")
    checks = serial._Identities()
    with progress.blocking("validating bounded candidate coverage and provenance"):
        inputs = _validate(Path(prepared), Path(scan_output), checks)
    output = Path(output).resolve()
    producers = _producers()
    for record in producers.values():
        checks.check(record, digest=True)
    binding = {
        "schema": "bounded_package_reduction_work/v1",
        "preparation": inputs["prepared_identity"],
        "scan": inputs["scan_identity"],
        "producers": producers,
        "output": str(output),
        "scientific_model": MODEL,
        "policy": POLICY,
    }
    completed, work_path = output / "REDUCTION.json", output / "REDUCTION_WORK.json"
    if completed.exists():
        report = runner.read_json(completed)
        if (
            report.get("complete") is not True
            or report.get("schema") != "bounded_package_reduction/v1"
            or any(
                report.get(key) != binding[key]
                for key in ("preparation", "scan", "producers", "scientific_model", "policy")
            )
        ):
            raise ValueError("Completed bounded reduction has different frozen inputs")
        for record in report["files"].values():
            checks.check(record, digest=True)
        for field in ("owner_windows", "terminal_evidence"):
            checks.check(report[field], digest=True)
        checks.recheck()
        return report
    if output.exists() and not work_path.exists():
        raise ValueError("Bounded reduction requires a new directory or its own checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    if work_path.exists():
        if runner.read_json(work_path) != binding:
            raise ValueError("Bounded reduction checkpoint inputs changed")
    else:
        runner.write_json(work_path, binding)
    work, candidates = output / "checkpoint", output / "checkpoint" / "terminal_candidates"
    work.mkdir(exist_ok=True)
    candidates.mkdir(exist_ok=True)
    empty_candidates = candidates / "empty.parquet"
    if not empty_candidates.exists():
        pq.write_table(pa.Table.from_batches([], schema=precursor.TERMINAL_CANDIDATE_SCHEMA), empty_candidates)
    started = time.monotonic()
    windows = precursor.load_owner_windows(inputs["base"], work / "owner_windows")
    with concurrent._connect(work, workers, memory_gb) as db:
        db.execute("CREATE TABLE IF NOT EXISTS reduction_stages(stage VARCHAR PRIMARY KEY,report VARCHAR)")
        stages = {}
        stages["population"] = expanded._stage(db, "population", lambda: _initialize(db, inputs, windows), progress)
        stages["baseline"] = expanded._stage(
            db,
            "baseline",
            lambda: _candidate_stage(db, inputs, None, inputs["base_scan"], checks, progress, candidates / "baseline"),
            progress,
        )
        for group, group_scan in inputs["groups"]:
            name = f"group_{group['group']:04d}"
            stages[name] = expanded._stage(
                db,
                name,
                lambda group=group, group_scan=group_scan, name=name: _candidate_stage(
                    db,
                    inputs,
                    group,
                    group_scan,
                    checks,
                    progress,
                    candidates / name,
                ),
                progress,
            )
        with progress.blocking("checking committed terminal candidate files"):
            for stage in stages.values():
                for record in stage.get("terminal_candidate_files", []):
                    checks.check(record, digest=True)
        with progress.blocking("verifying genuine protein-terminal candidate records"):
            terminal = precursor.terminal_evidence(
                candidates, inputs["base"], work / "terminal", workers, memory_gb, progress_seconds
            )
        stages["terminal"] = expanded._stage(db, "terminal", lambda: _project_terminal(db, terminal), progress)
        stages["factor_outputs"] = expanded._stage(db, "factor_outputs", lambda: _factor_outputs(db), progress)
        published = expanded._stage(
            db, "outputs", lambda: _write_outputs(db, inputs["base"], output, progress), progress, transaction=False
        )
        for record in published["files"].values():
            checks.check(record, digest=True)
        checks.recheck()
        report = {
            "schema": "bounded_package_reduction/v1",
            "complete": True,
            "scientific_model": MODEL,
            "policy": POLICY,
            "preparation": inputs["prepared_identity"],
            "scan": inputs["scan_identity"],
            "producers": producers,
            "population": inputs["base"]["population"],
            "references": inputs["base"]["references"],
            "auxiliary_taxonomy": inputs["base"]["auxiliary_taxonomy"],
            "source_preparation": inputs["preparation"]["source_preparation"],
            "source_scan": inputs["preparation"]["source_scan"],
            "source_reduction": inputs["preparation"]["source_reduction"],
            "source_database": inputs["base"]["database"],
            "sources": inputs["preparation"]["sources"],
            "baseline_queries": inputs["preparation"]["baseline_queries"],
            "original_query_coverage": inputs["preparation"]["original_query_coverage"],
            "bag_completeness": inputs["preparation"]["bag_completeness"],
            "groups": inputs["scan"]["groups"],
            "owner_windows": runner.identity(windows),
            "terminal_evidence": runner.identity(terminal),
            "mass_profile": runner.mass_profile(),
            "native_precursor": {
                "ppm": 20,
                "isotope_offsets": [0, 1, 2, 3],
                "max_variable_modifications": 3,
                "protein_terminal_rule": "start=0 or start=1 after initiator M",
                "interval_mass_constraint": False,
            },
            "execution": {"topology": topology, "memory_gb": memory_gb},
            "stages": stages,
            "search_complete": published["outputs"]["owner_outcomes.parquet"]["summary"].get("search_complete:false", 0)
            == 0,
            "elapsed_seconds": time.monotonic() - started,
            **published,
        }
        runner.write_json(completed, report)
    return report


@app.command("reduce")
def main(  # noqa: PLR0913 -- explicit CLI resource and provenance controls
    prepared: Path = typer.Option(...),
    scan_output: Path = typer.Option(...),
    output: Path = typer.Option(...),
    workers: int = typer.Option(..., min=1),
    memory_gb: int = typer.Option(..., min=1),
    progress_seconds: float = typer.Option(60, min=0.001),
) -> None:
    """Reduce complete bounded candidate scans without dropping accepted owners."""
    configure_logging(output.parent / "logs" / "reduce.log")
    report = reduce(prepared, scan_output, output, workers, memory_gb, progress_seconds)
    typer.echo(runner.compact(report))


if __name__ == "__main__":
    app()
