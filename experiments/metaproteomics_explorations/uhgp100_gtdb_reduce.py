"""Reduce a completed native UHGP-100 scan to spectrum-constrained GTDB LCA.

Taxonomic identities here are GTDB lineage labels, not NCBI TaxIDs. All compatible
protein hits are retained until after the owner-specific precursor-window join.
"""

# All interpolated SQL identifiers and rank expressions come from fixed local schemas.
# ruff: noqa: S608

import csv
import os
import sqlite3
import time
from pathlib import Path
from threading import Event, Thread

import duckdb
import pyarrow as pa
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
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
CHUNK_SIZE = 65536


def _same_identity(record: dict, path: Path, *, digest: bool = True) -> None:
    """Check recorded source identity, including the FASTA digest."""
    if set(record) != {"path", "size", "mtime_ns", "sha256"} or Path(record["path"]).resolve() != path.resolve():
        raise ValueError(f"Input identity does not describe {path}")
    runner.check_identity(record, digest=digest)


def _inputs(scan_path: Path, metadata_path: Path) -> tuple[dict, dict, dict, dict]:  # noqa: C901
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
    mapping_path = preparation_dir / "mapping.sqlite"
    _same_identity(preparation["files"]["mapping.sqlite"], mapping_path)
    _same_identity(scan["reference"], Path(scan["reference"]["path"]))
    for field in ("native_engine", "stats"):
        _same_identity(scan[field], Path(scan[field]["path"]))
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
    metadata = runner.identity(metadata_path)
    return scan, preparation, metadata, runner.identity(scan_path)


def _copy_sqlite(db: duckdb.DuckDBPyConnection, sqlite_path: Path) -> None:
    """Stream only the prepared relational columns; never materialize its rows in Python."""
    tables = {
        "patterns": ("pattern_id", "status"),
        "owners": ("owner_id", "sample", "source", "norm", "pattern_id", "evidence_complete", "status"),
        "windows": ("owner_id", "pattern_id", "low", "high"),
        "population": ("sample", "norm", "source"),
        "evidence_scope": ("sample", "source", "complete"),
    }
    source = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        for table, columns in tables.items():
            definition = ",".join(
                f'"{column}" {"BIGINT" if column in {"pattern_id", "owner_id", "low", "high", "complete", "evidence_complete"} else "VARCHAR"}'
                for column in columns
            )
            db.execute(f"CREATE TABLE {table} ({definition})")
            cursor = source.execute(f"SELECT {','.join(columns)} FROM {table}")
            while batch := cursor.fetchmany(CHUNK_SIZE):
                arrow = pa.RecordBatch.from_arrays(
                    [pa.array([row[i] for row in batch]) for i in range(len(columns))], names=list(columns)
                )
                db.register("input_batch", arrow)
                try:
                    db.execute(f"INSERT INTO {table} SELECT * FROM input_batch")
                finally:
                    db.unregister("input_batch")
    finally:
        source.close()


def _ingest_hits(db: duckdb.DuckDBPyConnection, scan: dict) -> None:
    db.execute("""CREATE TABLE hits AS SELECT CAST(NULL AS BIGINT) pattern_id,
        CAST(NULL AS BIGINT) mass, CAST(NULL AS VARCHAR) protein,
        CAST(NULL AS BIGINT) taxid WHERE false""")
    for record in scan["shards"]:
        path = Path(record["path"])
        with path.open(newline="") as stream:
            if next(csv.reader(stream, delimiter="\t"), None) != runner.HIT_HEADER:
                raise ValueError(f"Unexpected native hit columns: {path}")
        # TRY_CAST keeps malformed values in the table until the all-shard
        # validation; each large shard is read from GPFS only once.
        db.execute(
            """INSERT INTO hits
            SELECT TRY_CAST(pattern_id AS BIGINT), TRY_CAST(neutral_mass_units AS BIGINT),
                protein, TRY_CAST(taxid AS BIGINT)
            FROM read_csv(?, delim='\t', header=true, all_varchar=true)""",
            [str(path)],
        )
    invalid = db.execute("""SELECT count(*) FROM hits WHERE taxid IS DISTINCT FROM 0
        OR mass IS NULL OR mass<=0 OR pattern_id IS NULL OR pattern_id<0
        OR protein IS NULL OR protein=''""").fetchone()[0]
    if invalid:
        raise ValueError(f"Invalid UHGP-100 native hit records: {invalid}")
    unexpected = db.execute("""SELECT count(*) FROM hits h LEFT JOIN patterns p USING(pattern_id)
        WHERE p.pattern_id IS NULL OR p.status!='ready'""").fetchone()[0]
    if unexpected:
        raise ValueError(f"Native scan contains {unexpected} unknown/unseeded pattern hits")
    db.execute("""CREATE TABLE hit_genomes AS SELECT DISTINCT pattern_id,mass,
        CASE WHEN regexp_full_match(protein, 'MGYG[0-9]+_[0-9]+')
             THEN split_part(protein, '_', 1) ELSE NULL END genome
        FROM hits""")
    db.execute("DROP TABLE hits")


def _ingest_metadata(db: duckdb.DuckDBPyConnection, metadata_path: Path) -> None:
    with metadata_path.open(newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"), [])
    if header.count("Genome") != 1 or header.count("Lineage") != 1:
        raise ValueError("GTDB metadata must contain exactly one Genome and Lineage column")
    # Group duplicate Genome rows before joining so a conflicting annotation is
    # unresolved rather than silently choosing a first/last metadata entry.
    db.execute(
        """CREATE TABLE metadata_raw AS SELECT Genome AS genome, Lineage AS lineage
        FROM read_csv(?, delim='\\t', header=true, all_varchar=true)""",
        [str(metadata_path)],
    )
    labels = ";".join(f"{prefix}__[^;]*" for prefix, _ in RANKS)
    fields = ",\n".join(
        f"CASE WHEN regexp_full_match(lineage, '^{labels}$') "
        f"THEN NULLIF(trim(split_part(lineage, ';', {index})), '{prefix}__') END AS {name}"
        for index, (prefix, name) in enumerate(RANKS, 1)
    )
    db.execute(
        f"""CREATE TABLE metadata AS WITH unique_metadata AS (
        SELECT genome, CASE WHEN count(DISTINCT lineage)=1 AND count(*)=count(lineage)
             THEN min(lineage) ELSE NULL END AS lineage
        FROM metadata_raw GROUP BY genome)
        SELECT genome, regexp_full_match(lineage, '^{labels}$') AND
            nullif(trim(split_part(lineage, ';', 1)), 'd__') IS NOT NULL AS valid,
            {fields} FROM unique_metadata"""
    )
    db.execute("DROP TABLE metadata_raw")


def _taxa(db: duckdb.DuckDBPyConnection) -> None:
    # Only mass witnesses in each owner's own windows qualify. The initial
    # native query windows are a pattern-wide union, not an owner's constraint.
    db.execute("""CREATE TABLE owner_genomes AS SELECT DISTINCT w.owner_id,h.genome
        FROM windows w JOIN hit_genomes h ON h.pattern_id=w.pattern_id
            AND h.mass BETWEEN w.low AND w.high""")
    db.execute("DROP TABLE hit_genomes")
    db.execute("""CREATE TABLE peptide_genomes AS SELECT DISTINCT o.norm,g.genome
        FROM owner_genomes g JOIN owners o USING(owner_id)""")
    aggregates = [
        "count(*) AS hit_genome_count",
        "count(*) FILTER (WHERE m.valid IS DISTINCT FROM true) AS unresolved_genome_count",
    ]
    for _, name in RANKS:
        aggregates += [
            f"bool_and(m.{name} IS NOT NULL) AS {name}_filled",
            f"min(m.{name}) AS {name}_min",
            f"max(m.{name}) AS {name}_max",
        ]
    for key, table, result in (
        ("owner_id", "owner_genomes", "owner_taxa"),
        ("norm", "peptide_genomes", "peptide_taxa"),
    ):
        db.execute(
            f"""CREATE TABLE {result} AS SELECT g.{key}, {", ".join(aggregates)}
            FROM {table} g LEFT JOIN metadata m ON g.genome=m.genome GROUP BY g.{key}"""
        )
    db.execute("DROP TABLE owner_genomes")
    db.execute("DROP TABLE peptide_genomes")
    db.execute("DROP TABLE metadata")


def _lineage_sql(alias: str, eligible: str) -> str:
    prefix = []
    columns = []
    for _, name in RANKS:
        prefix.append(f"coalesce({alias}.{name}_filled,false) AND {alias}.{name}_min={alias}.{name}_max")
        columns.append(f"CASE WHEN {eligible} AND {' AND '.join(prefix)} THEN {alias}.{name}_min END AS gtdb_{name}")
    return ",\n".join(columns)


def _finish_table(db: duckdb.DuckDBPyConnection, name: str, output: Path) -> dict:
    base = (
        "owner_id,sample,source,norm,pattern_id,evidence_complete,evidence_status,pattern_status"
        if name == "owner"
        else "norm,catalogue,appended,owner_count,population_memberships,population_coverage_complete,unseeded_owner_count"
    )
    db.execute(
        f"""COPY (
        SELECT {base}, search_complete, taxonomy_complete, has_compatible_hit,
            hit_genome_count, unresolved_genome_count, status,
            gtdb_domain,gtdb_phylum,gtdb_class,gtdb_order,gtdb_family,gtdb_genus,gtdb_species,
            CASE WHEN gtdb_domain IS NOT NULL THEN concat_ws(';',
                gtdb_domain,gtdb_phylum,gtdb_class,gtdb_order,gtdb_family,gtdb_genus,gtdb_species)
            END AS all_hit_gtdb_lineage,
            CASE WHEN gtdb_species IS NOT NULL THEN 'species'
                 WHEN gtdb_genus IS NOT NULL THEN 'genus'
                 WHEN gtdb_family IS NOT NULL THEN 'family'
                 WHEN gtdb_order IS NOT NULL THEN 'order'
                 WHEN gtdb_class IS NOT NULL THEN 'class'
                 WHEN gtdb_phylum IS NOT NULL THEN 'phylum'
                 WHEN gtdb_domain IS NOT NULL THEN 'domain'
                 WHEN taxonomy_complete AND has_compatible_hit THEN 'root'
            END AS gtdb_lca_rank
        FROM {name}_result ORDER BY {"owner_id" if name == "owner" else "norm"}
    ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)""",
        [str(output)],
    )
    return dict(db.execute(f"SELECT status,count(*) FROM {name}_result GROUP BY status ORDER BY status").fetchall())


def _produce(db: duckdb.DuckDBPyConnection, output: Path, preparation: dict) -> dict:
    db.execute(
        """CREATE TABLE owner_result AS WITH qualified AS (
        SELECT o.owner_id,o.sample,o.source,o.norm,o.pattern_id,o.evidence_complete,
            o.status AS evidence_status,p.status AS pattern_status,
            p.status='ready' AND o.evidence_complete=1 AS search_complete,
            coalesce(t.hit_genome_count,0) AS hit_genome_count,
            coalesce(t.unresolved_genome_count,0) AS unresolved_genome_count,
            t.* EXCLUDE(owner_id,hit_genome_count,unresolved_genome_count)
        FROM owners o JOIN patterns p USING(pattern_id)
        LEFT JOIN owner_taxa t USING(owner_id))
        SELECT *, hit_genome_count>0 AS has_compatible_hit,
            search_complete AND unresolved_genome_count=0 AS taxonomy_complete,
            CASE WHEN NOT search_complete AND pattern_status!='ready' THEN 'no_seed'
                 WHEN NOT search_complete THEN 'incomplete_evidence'
                 WHEN unresolved_genome_count>0 THEN 'unresolved_missing_metadata'
                 WHEN hit_genome_count>0 THEN 'complete_hit' ELSE 'complete_no_hit' END AS status,
        """
        + _lineage_sql("qualified", "search_complete AND unresolved_genome_count=0 AND hit_genome_count>0")
        + " FROM qualified"
    )
    db.execute("""CREATE TABLE membership AS SELECT p.sample,p.norm,p.source,s.complete,
            count(o.owner_id) AS owner_count,
            count(o.owner_id) FILTER (WHERE x.status!='ready') AS unseeded_owner_count
        FROM population p LEFT JOIN evidence_scope s ON p.sample=s.sample AND p.source=s.source
        LEFT JOIN owners o ON o.sample=p.sample AND o.source=p.source AND o.norm=p.norm
        LEFT JOIN patterns x ON x.pattern_id=o.pattern_id
        GROUP BY p.sample,p.norm,p.source,s.complete""")
    db.execute("""CREATE TABLE peptide_coverage AS SELECT norm,
        bool_or(source='catalogue') AS catalogue,bool_or(source='appended') AS appended,
        sum(owner_count) AS owner_count, count(*) AS population_memberships,
        bool_and(coalesce(complete=1,false) AND owner_count>0) AS population_coverage_complete,
        sum(unseeded_owner_count) AS unseeded_owner_count
        FROM membership GROUP BY norm""")
    db.execute(
        """CREATE TABLE peptide_result AS WITH qualified AS (
        SELECT c.*, coalesce(t.hit_genome_count,0) AS hit_genome_count,
            coalesce(t.unresolved_genome_count,0) AS unresolved_genome_count,
            t.* EXCLUDE(norm,hit_genome_count,unresolved_genome_count),
            c.population_coverage_complete AND c.unseeded_owner_count=0 AS search_complete
        FROM peptide_coverage c LEFT JOIN peptide_taxa t USING(norm))
        SELECT *,hit_genome_count>0 AS has_compatible_hit,
            search_complete AND unresolved_genome_count=0 AS taxonomy_complete,
            CASE WHEN NOT population_coverage_complete THEN 'incomplete_evidence'
                 WHEN unseeded_owner_count>0 AND hit_genome_count=0 THEN 'no_seed'
                 WHEN unseeded_owner_count>0 THEN 'incomplete_no_seed'
                 WHEN unresolved_genome_count>0 THEN 'unresolved_missing_metadata'
                 WHEN hit_genome_count>0 THEN 'complete_hit' ELSE 'complete_no_hit' END AS status,
        """
        + _lineage_sql("qualified", "search_complete AND unresolved_genome_count=0 AND hit_genome_count>0")
        + " FROM qualified"
    )
    owner_count = db.execute("SELECT count(*) FROM owner_result").fetchone()[0]
    peptide_count = db.execute("SELECT count(*) FROM peptide_result").fetchone()[0]
    if owner_count != preparation["owners"] or peptide_count != preparation["population"]["peptide_count"]:
        raise ValueError("Reduction lost prepared owners or frozen cohort peptides")
    return {
        "owner": _finish_table(db, "owner", output / "owner_gtdb_lca.parquet"),
        "peptide": _finish_table(db, "peptide", output / "peptide_gtdb_lca.parquet"),
    }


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
    started = time.monotonic()
    stage = ["loading frozen owners"]
    stop = Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            logger.info("GTDB reduction stage={} elapsed={:.0f}s", stage[0], time.monotonic() - started)

    monitor = Thread(target=heartbeat, daemon=True)
    monitor.start()
    work = output / "work.duckdb"
    db = duckdb.connect(
        str(work),
        config={
            "threads": min(threads, len(os.sched_getaffinity(0))),
            "memory_limit": f"{memory_gb}GB",
            "temp_directory": str(output / "spill"),
        },
    )
    try:
        for label, action in (
            ("loading frozen owners", lambda: _copy_sqlite(db, Path(preparation["files"]["mapping.sqlite"]["path"]))),
            ("ingesting all native hits", lambda: _ingest_hits(db, scan_state)),
            ("loading genome lineages", lambda: _ingest_metadata(db, metadata)),
            ("joining owner mass windows", lambda: _taxa(db)),
        ):
            stage[0] = label
            logger.info("GTDB reduction: {}", label)
            action()
        stage[0] = "publishing owner and peptide LCAs"
        logger.info("GTDB reduction: {}", stage[0])
        counts = _produce(db, output, preparation)
    finally:
        stop.set()
        monitor.join()
        db.close()
    work.unlink()
    (output / "work.duckdb.wal").unlink(missing_ok=True)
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
        "mapping": preparation["files"]["mapping.sqlite"],
        "metadata": metadata_identity,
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
