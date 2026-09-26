"""Run the existing analysis with DuckDB SQL, retaining only Parquet results."""

import os
import shutil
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
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scanner

app = typer.Typer(add_completion=False, no_args_is_help=True)
OUTPUT_NAMES = ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet")
PREPARED_SCHEMAS = {
    "queries": pa.schema([("query_id", pa.int64()), ("searchable", pa.int64())]),
    "owners": pa.schema(list(serial.OWNER_SCHEMA)[:8]),
    "norm_queries": pa.schema([("norm", pa.string()), ("query_id", pa.int64())]),
    "form_queries": pa.schema([("form_id", pa.int64()), ("query_id", pa.int64())]),
}
GROUP_SCHEMA = pa.schema(
    [("form_id", pa.int64()), ("bag_key", pa.int64()), ("bag_status", pa.string()), *serial.OUTCOME_FIELDS]
)


class _Rows:
    """Give existing row consumers independent, bounded DuckDB cursors."""

    def __init__(self, db: duckdb.DuckDBPyConnection) -> None:
        self.db = db

    def execute(self, sql: str) -> Iterator[tuple]:
        with closing(self.db.cursor()) as cursor:
            cursor.execute(sql)
            while batch := cursor.fetchmany(serial.BATCH_SIZE):
                yield from batch


def _connect(work: Path, threads: int, memory_gb: int) -> duckdb.DuckDBPyConnection:
    if threads < 1 or memory_gb < 1:
        raise ValueError("threads and memory_gb must be positive")
    return duckdb.connect(
        str(work / "work.duckdb"),
        config={
            "threads": threads,
            "memory_limit": f"{memory_gb}GB",
            "temp_directory": str(work / "spill"),
            "preserve_insertion_order": False,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        },
    )


def _load_prepared(db: duckdb.DuckDBPyConnection, path: Path) -> None:
    db.execute("CREATE SCHEMA prepared")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        for name, schema in PREPARED_SCHEMAS.items():
            db.register("_batch", pa.Table.from_batches([], schema=schema))
            db.execute(f"CREATE TABLE prepared.{name} AS SELECT * FROM _batch")  # noqa: S608 -- fixed table names
            cursor = source.execute(f"SELECT {','.join(schema.names)} FROM {name}")  # noqa: S608 -- fixed schema
            while batch := cursor.fetchmany(serial.BATCH_SIZE):
                arrays = [pa.array([row[i] for row in batch], type=field.type) for i, field in enumerate(schema)]
                db.register("_batch", pa.Table.from_arrays(arrays, schema=schema))
                db.execute(f"INSERT INTO prepared.{name} SELECT * FROM _batch")  # noqa: S608 -- fixed table names
            db.unregister("_batch")


def _ingest(db: duckdb.DuckDBPyConnection, scan: dict, checks: serial._Identities, progress: queries._Progress) -> int:  # noqa: C901 -- validation precedes deduplication and filtering
    paths = {reference: [] for reference in serial.REFERENCES}
    expected = Counter()
    with progress.blocking("validating frozen hit shards"):
        for shard in scan["shards"]:
            path = checks.check(shard["output"], digest=True)
            with pq.ParquetFile(path) as parquet:
                if not parquet.schema_arrow.equals(serial.HIT_SCHEMA, check_metadata=False):
                    raise ValueError(f"Invalid hit shard schema: {path}")
                if parquet.metadata.num_rows != shard["hit_count"]:
                    raise ValueError(f"Hit shard row count mismatch: {path}")
            paths[shard["reference"]].append(str(path))
            expected[shard["reference"]] += shard["hit_count"]
    db.execute("CREATE TABLE query_taxa(query_id BIGINT,taxid BIGINT)")
    db.execute("CREATE TABLE query_presence(query_id BIGINT,reference VARCHAR)")
    for reference, files in paths.items():
        if not files:
            continue
        keys = "query_id,taxid" if reference == "uniref100" else "query_id"
        with progress.blocking(f"deduplicating and validating {reference}"):
            db.execute(
                f"""CREATE TABLE hit_evidence AS
                SELECT {keys},count(*) AS hits,
                       bool_or(protein_id IS NULL OR protein_id='' OR record_id IS NULL OR record_id=''
                               OR header IS NULL OR header='') AS invalid_provenance
                FROM read_parquet(?) GROUP BY {keys}""",  # noqa: S608 -- fixed keys
                [files],
            )
            count, null_queries, invalid_provenance = db.execute(
                "SELECT coalesce(sum(hits),0),bool_or(query_id IS NULL),bool_or(invalid_provenance) FROM hit_evidence"
            ).fetchone()
            if count != expected[reference] or null_queries:
                raise ValueError(f"Hit count mismatch or null query ID in {reference}")
            if invalid_provenance:
                raise ValueError(f"Missing protein record provenance in {reference}")
            if (
                reference == "uniref100"
                and db.execute("SELECT 1 FROM hit_evidence WHERE taxid IS NULL OR taxid<=0 LIMIT 1").fetchone()
            ):
                raise ValueError("Invalid raw UniRef TaxID")
            if db.execute(
                "SELECT e.query_id FROM hit_evidence e ANTI JOIN prepared.queries q "
                "ON e.query_id=q.query_id AND q.searchable=1 LIMIT 1"
            ).fetchone():
                raise ValueError("Unknown or unsearchable hit query ID")
            if reference == "uniref100":
                db.execute("INSERT INTO query_taxa SELECT query_id,taxid FROM hit_evidence")
            else:
                db.execute("INSERT INTO query_presence SELECT query_id,? FROM hit_evidence", [reference])
            db.execute("DROP TABLE hit_evidence")
        progress.emit("Reduced {:,} {} raw hits", count, reference, stage=True)
    return sum(expected.values())


def _factor(db: duckdb.DuckDBPyConnection) -> None:
    for level, relation, key in (("norm", "norm_queries", "norm"), ("form", "form_queries", "form_id")):
        for suffix, value in (("taxa", "taxid"), ("presence", "reference")):
            db.execute(
                f"CREATE TABLE {level}_{suffix} AS SELECT DISTINCT l.{key},t.{value} "  # noqa: S608 -- fixed identifiers
                f"FROM prepared.{relation} l JOIN query_{suffix} t USING(query_id)"
            )
    db.execute("""
        CREATE TABLE population_norms AS
          SELECT norm,count(*) owner_count,bool_or(source='catalogue') catalogue,
                 bool_or(source='appended') appended,bool_and(bag_status<>'unsearchable') search_complete
          FROM prepared.owners GROUP BY norm;
        CREATE TABLE population_forms AS SELECT DISTINCT norm,form_id FROM prepared.owners;
        CREATE TABLE population_bags AS SELECT DISTINCT norm,bag_query_id query_id
          FROM prepared.owners WHERE bag_query_id IS NOT NULL;
        CREATE TABLE groups AS
          SELECT row_number() OVER (ORDER BY form_id,bag_key,bag_status) group_id,*
          FROM (SELECT DISTINCT form_id,coalesce(bag_query_id,-1) bag_key,bag_status,norm FROM prepared.owners);
    """)


def _group_rows(rows: _Rows, attribution: Callable) -> Iterator[dict]:
    streams = []
    for suffix, value in (("taxa", "taxid"), ("presence", "reference")):
        sql = (
            f"SELECT g.group_id,t.{value} FROM groups g JOIN norm_{suffix} t USING(norm) "  # noqa: S608 -- fixed identifiers
            f"UNION SELECT g.group_id,t.{value} FROM groups g JOIN form_{suffix} t USING(form_id) "
            f"UNION SELECT g.group_id,t.{value} FROM groups g JOIN query_{suffix} t ON t.query_id=g.bag_key ORDER BY 1,2"
        )
        streams.append(rows.execute(sql))
    with closing(streams[0]), closing(streams[1]):
        taxa = iter(groupby(streams[0], key=lambda row: row[0]))
        presence = iter(groupby(streams[1], key=lambda row: row[0]))
        next_taxa, next_presence = next(taxa, None), next(presence, None)
        for group_id, form, bag, status in rows.execute(
            "SELECT group_id,form_id,bag_key,bag_status FROM groups ORDER BY group_id"
        ):
            raw, references = [], set()
            if next_taxa is not None and next_taxa[0] == group_id:
                raw = [row[1] for row in next_taxa[1]]
                next_taxa = next(taxa, None)
            if next_presence is not None and next_presence[0] == group_id:
                references = {row[1] for row in next_presence[1]}
                next_presence = next(presence, None)
            yield {
                "form_id": form,
                "bag_key": bag,
                "bag_status": status,
                **serial._outcome(attribution, raw, references, search_complete=status != "unsearchable"),
            }
        if next_taxa is not None or next_presence is not None:
            raise ValueError("Evidence lies outside prepared owner groups")


def _execute(db, preparation, scan, checks, work, progress) -> dict:  # noqa: ANN001, PLR0913 -- local analysis stages
    timings = {}
    start = time.perf_counter()
    with progress.blocking("loading prepared ownership columns"):
        _load_prepared(db, Path(preparation["database"]["path"]))
    timings["prepared_import_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    raw_count = _ingest(db, scan, checks, progress)
    timings["ingest_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    with progress.blocking("factoring shared query evidence"):
        _factor(db)
    timings["factor_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    rows = _Rows(db)
    with progress.blocking("resolving taxonomy with existing scientific rules"):
        attribution = serial.taxonomy_resolver(preparation)
        serial._write_rows(
            work / "groups.parquet", GROUP_SCHEMA, _group_rows(rows, attribution), progress.emit, "owner groups"
        )
        db.read_parquet(str(work / "groups.parquet")).create_view("group_outcomes")
        owner_summary, peptide_summary = Counter(), Counter()
        owners = serial._write_rows(
            work / OUTPUT_NAMES[0],
            serial.OWNER_SCHEMA,
            serial._owner_rows(rows),
            progress.emit,
            "owners",
            owner_summary,
        )
        peptides = serial._write_rows(
            work / OUTPUT_NAMES[1],
            serial.PEPTIDE_SCHEMA,
            serial._peptide_rows(rows, attribution),
            progress.emit,
            "peptides",
            peptide_summary,
        )
        memberships = serial._write_rows(
            work / OUTPUT_NAMES[2],
            serial.MEMBERSHIP_SCHEMA,
            serial._membership_rows(rows),
            progress.emit,
            "memberships",
        )
    timings["attribution_output_seconds"] = time.perf_counter() - start
    if owners != preparation["population"]["owners"] or peptides != preparation["population"]["norms"]:
        raise ValueError("Reduction lost owners or peptide denominators")
    return {
        "owners": owners,
        "peptides": peptides,
        "memberships": memberships,
        "raw_hit_count": raw_count,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
        "timing": timings,
    }


def reduce(  # noqa: PLR0913 -- explicit analysis paths and resource limits
    prepared: Path,
    scan_output: Path,
    output: Path,
    *,
    scratch_root: Path,
    threads: int,
    memory_gb: int,
    progress_seconds: float = 60,
) -> dict:
    """Reduce a complete scan using native SQL and unchanged scientific attribution.

    Parameters
    ----------
    prepared, scan_output : pathlib.Path
        Complete preparation and scan directories or their manifests.
    output, scratch_root : pathlib.Path
        Fresh durable result directory and writable local temporary storage.
    threads, memory_gb : int
        Native thread count and DuckDB memory budget; taxonomy needs extra RAM.
    progress_seconds : float
        Interval between lightweight stage heartbeats.

    Returns
    -------
    dict
        Completion manifest binding the three Parquet outputs to their inputs.
    """
    topology = scanner._topology(threads)
    for key in ("start_method", "query_sharing", "matcher_indices"):
        del topology[key]
    progress = queries._Progress(progress_seconds)
    checks = serial._Identities()
    producers = {
        "reducer": serial.identity(__file__),
        "scientific_helpers": serial.identity(serial.__file__),
        "taxonomy": serial.identity(serial.taxonomy_resolver.__code__.co_filename),
    }
    for record in producers.values():
        checks.check(record, digest=True)
    with progress.blocking("validating complete input provenance"):
        preparation, scan, prepared_identity, scan_identity = serial._validate_manifests(prepared, scan_output, checks)
        database = checks.check(preparation["database"], digest=True)
        if scanner.query_coverage(database) != scan["query_coverage"]:
            raise ValueError("Prepared query coverage changed")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scratch_root.mkdir(parents=True, exist_ok=True)
    old_affinity = os.sched_getaffinity(0)
    old_temp = os.environ.get("SQLITE_TMPDIR")
    try:
        os.sched_setaffinity(0, set(topology["worker_cpus"]))
        with TemporaryDirectory(prefix="package-reduction-", dir=scratch_root) as directory:
            work = Path(directory)
            os.environ["SQLITE_TMPDIR"] = str(work)
            with (
                closing(sqlite3.connect(":memory:", uri=True)) as source,
                progress.blocking("validating the prepared census"),
            ):
                source.execute("ATTACH DATABASE ? AS prepared", (database.resolve().as_uri() + "?mode=ro&immutable=1",))
                population = serial._validate_prepared_database(source, preparation, checks)
            with _connect(work, threads, memory_gb) as db:
                result = _execute(db, preparation, scan, checks, work, progress)
            checks.recheck()
            files = {}
            for name in OUTPUT_NAMES:
                expected = serial.identity(work / name)
                shutil.copyfile(work / name, output / name)
                files[name] = serial.identity(output / name)
                if files[name]["sha256"] != expected["sha256"]:
                    raise ValueError(f"Result copy changed: {name}")
    finally:
        os.sched_setaffinity(0, old_affinity)
        if old_temp is None:
            os.environ.pop("SQLITE_TMPDIR", None)
        else:
            os.environ["SQLITE_TMPDIR"] = old_temp
    checks.recheck()
    report = {
        **result,
        "schema": "package_mapping_reduction/v1",
        "scientific_model": serial.MODEL,
        "policy": serial.POLICY,
        "complete": True,
        "execution_complete": True,
        "search_complete": result["peptide_summary"].get("search_complete:false", 0) == 0,
        "population": population,
        "preparation": prepared_identity,
        "scan": scan_identity,
        "references": preparation["references"],
        "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
        "raw_shards_retained": True,
        "files": files,
        "producers": producers,
        "execution": {
            "duckdb_version": duckdb.__version__,
            "threads": threads,
            "memory_gb": memory_gb,
            "topology": topology,
            "job_id": os.environ.get("SLURM_JOB_ID"),
        },
    }
    serial.write_json(output / "REDUCTION.json", report)
    progress.emit(
        "Published complete reduction of {:,} owners and {:,} peptides",
        result["owners"],
        result["peptides"],
        stage=True,
    )
    return report


@app.command()
def main(  # noqa: PLR0913 -- explicit analysis input/resource options
    prepared: Path = typer.Option(...),
    scan_output: Path = typer.Option(...),
    output: Path = typer.Option(...),
    scratch_root: Path = typer.Option(...),
    threads: int = typer.Option(..., min=1),
    memory_gb: int = typer.Option(..., min=1),
    progress_seconds: float = typer.Option(60, min=1),
) -> None:
    """Run threaded SQL reduction; retain only the final Parquet results and provenance."""
    configure_logging(output.parent / f"{output.name}.reduce.log")
    reduce(
        prepared,
        scan_output,
        output,
        scratch_root=scratch_root,
        threads=threads,
        memory_gb=memory_gb,
        progress_seconds=progress_seconds,
    )


if __name__ == "__main__":
    app()
