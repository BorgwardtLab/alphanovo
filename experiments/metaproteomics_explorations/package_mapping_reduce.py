"""Reduce package-sequence searches without expanding variants onto spectral owners."""

import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import package_mapping_queries as query_io
from experiments.metaproteomics_explorations import taxonomy_summary as taxonomy_io
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage
from outputs.anchor_mapping_runner import (
    check_identity,
    identity,
    read_json,
    result_status,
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
        before = self._physical_state(Path(path))
        previous = self.checked.get(path)
        if previous is not None:
            if previous[0] != record:
                raise ValueError(f"Conflicting identities for {path}")
            if previous[2] != before:
                raise ValueError(f"Frozen file changed after validation: {path}")
            if previous[1] or not digest:
                return Path(path)
        checked = check_identity({**record, "path": path}, digest=digest)
        after = self._physical_state(checked)
        if before != after:
            raise ValueError(f"Frozen file changed during validation: {path}")
        self.checked[path] = (dict(record), digest, after)
        return checked

    @staticmethod
    def _physical_state(path: Path) -> tuple[int, int, int, int, int]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def recheck(self) -> None:
        for record, _, physical in self.checked.values():
            if self._physical_state(Path(record["path"])) != physical:
                raise ValueError(f"Frozen file changed after validation: {record['path']}")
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


def _file(preparation: dict, name: str) -> Path:
    return Path(preparation["files"][f"{name}.parquet"]["path"])


def _emit(progress: Callable | query_io._Progress | _Progress, *args, **kwargs) -> None:
    if isinstance(progress, query_io._Progress):
        progress.emit(*args, **kwargs)
    else:
        progress(*args, **kwargs)


def _join_files(  # noqa: PLR0913 -- explicit bounded scientific stages
    left: Path,
    right: Path,
    left_keys: tuple[str, ...],
    right_keys: tuple[str, ...],
    schema: pa.Schema,
    output: Path,
    memory_bytes: int,
    *,
    how: str = "inner",
) -> Path:
    files.write_batches(
        output,
        schema,
        files.merge_join(
            query_io.relation(left, left_keys),
            query_io.relation(right, right_keys),
            left_keys,
            right_keys,
            schema,
            how=how,
            memory_bytes=memory_bytes,
        ),
    )
    return output


def _sort(path: Path, output: Path, keys: tuple[str, ...], memory_bytes: int, *, unique: bool = False) -> Path:
    files.external_sort(path, output, keys, memory_bytes=memory_bytes, unique=unique)
    return output


def _reject_invalid(mask: pa.Array, message: str) -> None:
    if pc.any(pc.fill_null(mask, True)).as_py():  # noqa: FBT003 -- required NULL fields are invalid
        raise ValueError(message)


def _ordered_unique(path: Path, keys: tuple[str, ...]) -> bool:
    previous = None
    for batch in files.scan_batches(path, columns=keys):
        if not len(batch):
            continue
        first = tuple((value is None, value) for value in (batch.column(name)[0].as_py() for name in keys))
        if previous is not None and previous >= first:
            return False
        equal = pa.array(np.ones(len(batch) - 1, dtype=bool))
        decreasing = pa.array(np.zeros(len(batch) - 1, dtype=bool))
        for name in keys:
            column = batch.column(name)
            left, right = column.slice(0, len(batch) - 1), column.slice(1)
            left_null, right_null = pc.is_null(left), pc.is_null(right)
            greater = pc.or_(
                pc.fill_null(pc.greater(left, right), False),  # noqa: FBT003 -- NULL order is handled separately
                pc.and_(left_null, pc.invert(right_null)),
            )
            decreasing = pc.or_(decreasing, pc.and_(equal, greater))
            same = pc.or_(
                pc.fill_null(pc.equal(left, right), False),  # noqa: FBT003 -- NULL equality is handled separately
                pc.and_(left_null, right_null),
            )
            equal = pc.and_(equal, same)
        if pc.any(pc.or_(decreasing, equal)).as_py():
            return False
        previous = tuple(
            (value is None, value) for value in (batch.column(name)[len(batch) - 1].as_py() for name in keys)
        )
    return True


def _validate_prepared_files(  # noqa: C901, PLR0912, PLR0915 -- explicit bounded scientific stages
    preparation: dict, checks: _Identities, memory_gb: int = 1, *, checked_query_coverage: dict | None = None
) -> dict:
    memory_bytes = memory_gb * 1024**3
    paths = {}
    for name, schema in query_io.GRAPH_SCHEMAS.items():
        path = checks.check(preparation["files"][f"{name}.parquet"], digest=True)
        if not pq.read_schema(path).equals(schema):
            raise ValueError(f"Invalid prepared relation schema: {name}")
        paths[name] = path
    coverage = query_coverage(paths["queries"]) if checked_query_coverage is None else checked_query_coverage
    if coverage["counts"] != preparation["query_counts"]:
        raise ValueError("Prepared query census mismatch")
    evidence_ids = set()
    for row in files.scan_rows(paths["evidence_files"]):
        if type(row["file_id"]) is not int or row["file_id"] < 1 or row["file_id"] in evidence_ids:
            raise ValueError("Invalid evidence file ID")
        evidence_ids.add(row["file_id"])
        checks.check({name: row[name] for name in ("path", "sha256", "size", "mtime_ns")})
    evidence_values = pa.array(sorted(evidence_ids), type=pa.int64())
    sources = pa.array(query_io.SOURCES)
    statuses = pa.array(["searchable", "unsearchable", "not_applicable"])
    for batch in files.scan_batches(paths["owners"]):
        invalid = pc.or_(
            pc.less_equal(batch.column("owner_id"), 0), pc.invert(pc.is_in(batch.column("source"), value_set=sources))
        )
        for name in ("sample", "spectrum", "norm"):
            invalid = pc.or_(invalid, pc.equal(batch.column(name), ""))
        _reject_invalid(invalid, "Invalid prepared owner")
        _reject_invalid(
            pc.or_(
                pc.invert(pc.is_in(batch.column("evidence_file_id"), value_set=evidence_values)),
                pc.less(batch.column("evidence_row"), 0),
            ),
            "Owner evidence linkage is invalid",
        )
        _reject_invalid(
            pc.or_(
                pc.invert(pc.is_in(batch.column("bag_status"), value_set=statuses)),
                pc.not_equal(
                    pc.equal(batch.column("bag_status"), "not_applicable"), pc.is_null(batch.column("bag_query_id"))
                ),
            ),
            "Invalid owner/form/bag ownership",
        )
    with TemporaryDirectory(prefix="validate-package-files-") as temporary:
        work = Path(temporary)
        for name, keys in (
            ("owners", ("owner_id",)),
            ("owners", ("sample", "spectrum")),
            ("forms", ("form_id",)),
            ("norm_queries", ("norm", "query_id", "mode")),
            ("form_queries", ("form_id", "query_id")),
        ):
            if _ordered_unique(paths[name], keys):
                continue
            key_values = query_io.project(paths[name], work / "keys.parquet", {key: key for key in keys})
            unique = _sort(key_values, work / "unique.parquet", keys, memory_bytes, unique=True)
            if query_io.relation(unique, ()).rows != query_io.relation(paths[name], ()).rows:
                raise ValueError(f"Duplicate prepared relation key: {name}")
        form_keys = query_io.project(
            paths["forms"], work / "form_keys.parquet", {"form_id": "linked_form_id", "norm": "form_norm"}
        )
        form_keys = _sort(form_keys, work / "form_keys.sorted.parquet", ("linked_form_id",), memory_bytes)
        owners = query_io.project(
            paths["owners"], work / "owners.form.values.parquet", {"form_id": "form_id", "norm": "norm"}
        )
        owners = _sort(owners, work / "owners.form.parquet", ("form_id",), memory_bytes)
        schema = pa.schema([*pq.read_schema(owners), ("linked_form_id", pa.int64()), ("form_norm", pa.string())])
        linked = _join_files(
            owners,
            form_keys,
            ("form_id",),
            ("linked_form_id",),
            schema,
            work / "owners.checked.parquet",
            memory_bytes,
            how="left",
        )
        for batch in files.scan_batches(linked):
            _reject_invalid(
                pc.or_(
                    pc.is_null(batch.column("linked_form_id")),
                    pc.not_equal(batch.column("norm"), batch.column("form_norm")),
                ),
                "Invalid owner/form/bag ownership",
            )
        query_keys = query_io.project(
            paths["queries"],
            work / "query_keys.parquet",
            {
                "query_id": "linked_query_id",
                "kind": "query_kind",
                "searchable": "query_searchable",
            },
        )
        owners = query_io.project(
            paths["owners"],
            work / "owners.bag.values.parquet",
            {"bag_query_id": "bag_query_id", "bag_status": "bag_status"},
        )
        owners = _sort(owners, work / "owners.bag.parquet", ("bag_query_id",), memory_bytes)
        schema = pa.schema(
            [
                *pq.read_schema(owners),
                ("linked_query_id", pa.int64()),
                ("query_kind", pa.string()),
                ("query_searchable", pa.bool_()),
            ]
        )
        linked = _join_files(
            owners,
            query_keys,
            ("bag_query_id",),
            ("linked_query_id",),
            schema,
            work / "bags.checked.parquet",
            memory_bytes,
            how="left",
        )
        for batch in files.scan_batches(linked):
            selected = batch.filter(pc.not_equal(batch.column("bag_status"), "not_applicable"))
            _reject_invalid(
                pc.or_(
                    pc.or_(
                        pc.is_null(selected.column("linked_query_id")),
                        pc.not_equal(selected.column("query_kind"), "bag"),
                    ),
                    pc.not_equal(
                        selected.column("query_searchable"), pc.equal(selected.column("bag_status"), "searchable")
                    ),
                ),
                "Invalid owner/form/bag ownership",
            )
        for name, schema in (
            ("norm_queries", query_io.NORM_QUERY_SCHEMA),
            ("form_queries", query_io.FORM_QUERY_SCHEMA),
        ):
            links = _sort(paths[name], work / f"{name}.ordered.parquet", ("query_id",), memory_bytes)
            joined_schema = pa.schema([*schema, ("linked_query_id", pa.int64()), ("query_kind", pa.string())])
            linked = _join_files(
                links,
                query_keys,
                ("query_id",),
                ("linked_query_id",),
                joined_schema,
                work / f"{name}.checked.parquet",
                memory_bytes,
                how="left",
            )
            for batch in files.scan_batches(linked):
                invalid = pc.or_(
                    pc.is_null(batch.column("linked_query_id")), pc.not_equal(batch.column("query_kind"), "sequence")
                )
                if name == "norm_queries":
                    invalid = pc.or_(invalid, pc.equal(batch.column("norm"), ""))
                    invalid = pc.or_(
                        invalid, pc.invert(pc.is_in(batch.column("mode"), value_set=pa.array(["exact", "mass_swap"])))
                    )
                _reject_invalid(invalid, "Invalid sequence ownership")
        form_links = _sort(paths["form_queries"], work / "formlinks.ordered.parquet", ("form_id",), memory_bytes)
        schema = pa.schema([*query_io.FORM_QUERY_SCHEMA, ("linked_form_id", pa.int64())])
        linked = _join_files(
            form_links,
            form_keys,
            ("form_id",),
            ("linked_form_id",),
            schema,
            work / "formlinks.checked.parquet",
            memory_bytes,
            how="left",
        )
        for batch in files.scan_batches(linked, columns=["linked_form_id"]):
            _reject_invalid(pc.is_null(batch.column("linked_form_id")), "Invalid modified-form ownership")
        exact_schema = pa.schema([("norm", pa.string())])
        files.write_batches(
            work / "exact.raw.parquet",
            exact_schema,
            (
                batch.filter(pc.equal(batch.column("mode"), "exact")).select(["norm"])
                for batch in files.scan_batches(paths["norm_queries"])
            ),
        )
        exact = _sort(work / "exact.raw.parquet", work / "exact.parquet", ("norm",), memory_bytes, unique=True)
        norms = query_io.project(paths["owners"], work / "norms.raw.parquet", {"norm": "owner_norm"})
        norms = _sort(norms, work / "norms.parquet", ("owner_norm",), memory_bytes, unique=True)
        schema = pa.schema([("owner_norm", pa.string()), ("norm", pa.string())])
        linked = _join_files(
            norms, exact, ("owner_norm",), ("norm",), schema, work / "exact.checked.parquet", memory_bytes, how="left"
        )
        for batch in files.scan_batches(linked, columns=["norm"]):
            _reject_invalid(pc.is_null(batch.column("norm")), "Owner peptide lacks an exact query")
        query_io.project(paths["owners"], work / "owners.parquet", {"source": "source", "norm": "norm"})
        population = query_io._owner_population(work, memory_bytes)
    if population != preparation.get("population"):
        raise ValueError("Prepared owner/peptide/source census mismatch or population incomplete")
    return population


TAXA_SCHEMA = pa.schema([("query_id", pa.int64()), ("taxid", pa.int64())])
PRESENCE_SCHEMA = pa.schema([("query_id", pa.int64()), ("reference", pa.string())])
GROUP_SCHEMA = pa.schema(
    [
        ("group_id", pa.int64()),
        ("form_id", pa.int64()),
        ("bag_key", pa.int64()),
        ("bag_status", pa.string()),
        ("norm", pa.string()),
        ("owner_count", pa.int64()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
        ("search_complete", pa.bool_()),
    ]
)
POPULATION_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("owner_count", pa.int64()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
        ("search_complete", pa.bool_()),
    ]
)


def _validate_hit_batch(batch: pa.RecordBatch, reference: str, path: Path) -> None:
    for name in ("query_id", "protein_id", "record_id", "header"):
        values = batch.column(name)
        if values.null_count or (name != "query_id" and pc.any(pc.equal(values, "")).as_py()):
            raise ValueError(f"Invalid protein provenance in {path}")
    if reference == "uniref100":
        values = batch.column("taxid")
        if values.null_count or pc.any(pc.less_equal(values, 0)).as_py():
            raise ValueError("UniRef hit is missing a positive integer TaxID")


def _ingest(  # noqa: C901, PLR0913 -- exhaustive evidence, provenance and resource validation
    scan: dict,
    checks: _Identities,
    work: Path,
    progress: Callable | query_io._Progress | _Progress,
    memory_gb: int,
    *,
    query_path: Path,
    threads: int = 1,
) -> dict:
    memory_bytes = memory_gb * 1024**3
    totals = Counter()

    def batches(*, reference_numeric: bool) -> Iterator[pa.RecordBatch | pa.Table]:
        for shard in scan["shards"]:
            if (shard["reference"] == "uniref100") != reference_numeric:
                continue
            path = checks.check(shard["output"], digest=True)
            with pq.ParquetFile(path) as parquet:
                if not parquet.schema_arrow.equals(HIT_SCHEMA) or parquet.metadata.num_rows != shard["hit_count"]:
                    raise ValueError(f"Invalid hit-shard schema/count: {path}")
                consumed = 0
                for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
                    _validate_hit_batch(batch, shard["reference"], path)
                    table = pa.Table.from_batches([batch])
                    if reference_numeric:
                        yield table.select(TAXA_SCHEMA.names)
                    else:
                        yield table.select(["query_id"]).append_column(
                            "reference", pa.repeat(shard["reference"], len(table))
                        )
                    consumed += len(batch)
                    totals["raw"] += len(batch)
                    _emit(progress, "Reduced {:,} raw protein hits", totals["raw"])
                if consumed != shard["hit_count"]:
                    raise ValueError(f"Did not consume all hit rows: {path}")

    for name, schema, numeric in (("query_taxa", TAXA_SCHEMA, True), ("query_presence", PRESENCE_SCHEMA, False)):
        files.sort_relation(
            batches(reference_numeric=numeric),
            schema,
            tuple(schema.names),
            work / f"{name}.parquet",
            memory_bytes=memory_bytes,
            unique=True,
            threads=threads,
        )
    observed_schema = pa.schema([("query_id", pa.int64())])

    def observed_ids() -> Iterator[pa.Table]:
        for name in ("query_taxa", "query_presence"):
            previous = None
            for batch in files.scan_batches(work / f"{name}.parquet", columns=["query_id"]):
                table, previous = files._deduplicate(pa.Table.from_batches([batch]), ("query_id",), previous)
                yield table

    files.sort_relation(
        observed_ids(),
        observed_schema,
        ("query_id",),
        work / "observed.parquet",
        memory_bytes=memory_bytes,
        unique=True,
    )
    searchable = work / "searchable.ids.parquet"
    files.write_batches(
        searchable,
        observed_schema,
        (
            batch.filter(batch.column("searchable")).select(["query_id"])
            for batch in files.scan_batches(query_path, columns=["query_id", "searchable"])
        ),
    )
    lookup = files.build_lookup(searchable, "query_id", work / "searchable.index")
    keys = np.load(lookup["keys"], mmap_mode="r", allow_pickle=False)
    try:
        for batch in files.scan_batches(work / "observed.parquet"):
            ids = batch.column("query_id").to_numpy()
            positions = np.searchsorted(keys, ids)
            found = positions < len(keys)
            if len(keys):
                found[found] = keys[positions[found]] == ids[found]
            if not found.all():
                raise ValueError("Unknown or unsearchable hit query ID")
    finally:
        del keys
    return {
        "query_taxa": work / "query_taxa.parquet",
        "query_presence": work / "query_presence.parquet",
        "raw_count": totals["raw"],
    }


def _aggregate_batches(
    batches: Iterable[pa.RecordBatch | pa.Table], keys: tuple[str, ...], schema: pa.Schema, aggregates: dict[str, str]
) -> Iterator[pa.Table]:
    """Reduce sorted groups natively, retaining only one cross-batch boundary."""
    operations = list(aggregates.items())

    def grouped(table: pa.Table) -> pa.Table:
        result = table.group_by(list(keys), use_threads=False).aggregate(operations)
        result = result.rename_columns([*keys, *aggregates]).select(schema.names).cast(schema)
        return result.take(pc.sort_indices(result, sort_keys=[(name, "ascending") for name in keys]))

    def key(table: pa.Table, index: int) -> tuple:
        return tuple(table[name][index].as_py() for name in keys)

    pending = None
    for batch in batches:
        current = grouped(batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch]))
        if not len(current):
            continue
        if pending is not None:
            previous_key, current_key = key(pending, 0), key(current, 0)
            if previous_key > current_key:
                raise ValueError("Aggregation input is not sorted by its group keys")
            if previous_key == current_key:
                first = grouped(pa.concat_tables([pending, current.slice(0, 1)]))
                current = pa.concat_tables([first, current.slice(1)])
            else:
                yield pending
        if len(current) > 1:
            yield current.slice(0, len(current) - 1)
        pending = current.slice(len(current) - 1)
    if pending is not None:
        yield pending


def _aggregate(path: Path, output: Path, keys: tuple[str, ...], schema: pa.Schema, aggregates: dict[str, str]) -> Path:
    files.write_batches(output, schema, _aggregate_batches(files.scan_batches(path), keys, schema, aggregates))
    return output


def _factor(  # noqa: C901, PLR0913, PLR0915 -- explicit bounded scientific stages
    preparation: dict,
    evidence: dict,
    work: Path,
    memory_gb: int,
    progress: Callable | query_io._Progress | _Progress,
    *,
    extra_norm_evidence: dict | None = None,
    owner_completeness: Path | None = None,
) -> dict:
    memory_bytes = memory_gb * 1024**3
    result = {**evidence, "owner_completeness": owner_completeness}
    active_schema = pa.schema([("query_id", pa.int64())])
    active = files.sort_relation(
        (
            batch
            for name in ("query_taxa", "query_presence")
            for batch in files.scan_batches(evidence[name], columns=["query_id"])
        ),
        active_schema,
        ("query_id",),
        work / "active_queries.parquet",
        memory_bytes=memory_bytes,
        unique=True,
    )
    lookup = files.build_lookup(active.paths[0], "query_id", work / "active_query_index")
    active_ids = np.load(lookup["keys"], mmap_mode="r", allow_pickle=False)
    for level, name, key in (("norm", "norm_queries", "norm"), ("form", "form_queries", "form_id")):
        schema = pa.schema([(key, pa.string() if key == "norm" else pa.int64()), ("link_query_id", pa.int64())])

        def selected_links() -> Iterator[pa.Table]:
            for batch in files.scan_batches(_file(preparation, name), columns=[key, "query_id"]):
                ids = batch.column("query_id").to_numpy()
                selected = np.zeros(len(batch), dtype=bool)
                if len(active_ids):
                    positions = np.searchsorted(active_ids, ids)
                    within = positions < len(active_ids)
                    selected[within] = active_ids[positions[within]] == ids[within]
                if selected.any():
                    yield pa.Table.from_batches([batch]).filter(pa.array(selected)).rename_columns(schema.names)

        links = work / f"{level}.link.keys.parquet"
        files.write_batches(links, schema, selected_links())
        links = _sort(links, work / f"{level}.links.parquet", ("link_query_id", key), memory_bytes, unique=True)
        for suffix, value, dtype in (("taxa", "taxid", pa.int64()), ("presence", "reference", pa.string())):
            right = query_io.project(
                evidence[f"query_{suffix}"],
                work / f"{level}.{suffix}.keys.parquet",
                {"query_id": "evidence_query_id", value: value},
            )
            schema = pa.schema([(key, pa.string() if key == "norm" else pa.int64()), (value, dtype)])
            joined = files.merge_join(
                query_io.relation(links, ("link_query_id",)),
                query_io.relation(right, ("evidence_query_id",)),
                ("link_query_id",),
                ("evidence_query_id",),
                schema,
                memory_bytes=memory_bytes,
            )
            sources = [joined]

            def combined() -> Iterator[pa.RecordBatch | pa.Table]:
                yield from sources[0]
                if level == "norm" and extra_norm_evidence is not None and f"norm_{suffix}" in extra_norm_evidence:
                    yield from files.scan_batches(extra_norm_evidence[f"norm_{suffix}"], schema=schema)

            target = work / f"{level}_{suffix}.parquet"
            files.sort_relation(combined(), schema, tuple(schema.names), target, memory_bytes=memory_bytes, unique=True)
            result[f"{level}_{suffix}"] = target
    group_values_schema = pa.schema(list(GROUP_SCHEMA)[1:])
    owner_source = _file(preparation, "owners")
    if owner_completeness is not None:
        complete = query_io.project(
            owner_completeness,
            work / "owner_completeness.keys.parquet",
            {"owner_id": "complete_owner_id", "search_complete": "search_complete"},
        )
        complete = _sort(complete, work / "owner_completeness.ordered.parquet", ("complete_owner_id",), memory_bytes)
        owner_source = _sort(owner_source, work / "owners.complete.ordered.parquet", ("owner_id",), memory_bytes)
        schema = pa.schema([*query_io.OWNER_SCHEMA, ("search_complete", pa.bool_())])
        owner_source = _join_files(
            owner_source,
            complete,
            ("owner_id",),
            ("complete_owner_id",),
            schema,
            work / "owners.complete.parquet",
            memory_bytes,
            how="left",
        )
        if any(row["search_complete"] is None for row in files.scan_rows(owner_source, columns=["search_complete"])):
            raise ValueError("Owner completeness does not cover every prepared owner")

    def group_values() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in files.scan_batches(owner_source):
            table = pa.Table.from_batches([batch])
            yield pa.table(
                {
                    "form_id": table["form_id"],
                    "bag_key": pc.fill_null(table["bag_query_id"], -1),
                    "bag_status": table["bag_status"],
                    "norm": table["norm"],
                    "owner_count": pa.repeat(1, len(table)),
                    "catalogue": pc.equal(table["source"], "catalogue"),
                    "appended": pc.equal(table["source"], "appended"),
                    "search_complete": table["search_complete"]
                    if owner_completeness is not None
                    else pc.not_equal(table["bag_status"], "unsearchable"),
                },
                schema=group_values_schema,
            )

    keys = ("form_id", "bag_key", "bag_status", "norm")
    files.sort_relation(
        group_values(), group_values_schema, keys, work / "group_values.parquet", memory_bytes=memory_bytes
    )
    grouped = _aggregate(
        work / "group_values.parquet",
        work / "group_aggregates.parquet",
        keys,
        group_values_schema,
        {"owner_count": "sum", "catalogue": "max", "appended": "max", "search_complete": "min"},
    )
    query_io._numbered(grouped, work / "groups.parquet", GROUP_SCHEMA, "group_id")
    result["groups"] = work / "groups.parquet"
    norms = query_io.project(
        result["groups"], work / "population_norm_values.parquet", {name: name for name in POPULATION_SCHEMA.names}
    )
    norms = _sort(norms, work / "population_norm_ordered.parquet", ("norm",), memory_bytes)
    result["population_norms"] = _aggregate(
        norms,
        work / "population_norms.parquet",
        ("norm",),
        POPULATION_SCHEMA,
        {"owner_count": "sum", "catalogue": "max", "appended": "max", "search_complete": "min"},
    )
    for name, columns in (
        ("population_forms", {"norm": "norm", "form_id": "form_id"}),
        ("population_bags", {"norm": "norm", "bag_key": "query_id"}),
    ):
        path = query_io.project(result["groups"], work / f"{name}.raw.parquet", columns)
        if name == "population_bags":
            schema = pq.read_schema(path)
            files.write_batches(
                work / f"{name}.selected.parquet",
                schema,
                (
                    pa.Table.from_batches([batch]).filter(pc.greater_equal(batch.column("query_id"), 0))
                    for batch in files.scan_batches(path)
                ),
            )
            path = work / f"{name}.selected.parquet"
        result[name] = _sort(path, work / f"{name}.parquet", tuple(columns.values()), memory_bytes, unique=True)
    _emit(progress, "Factored shared query evidence and ownership files", stage=True)
    return result


def _outcome(values: dict, references: set[str], *, search_complete: bool) -> dict:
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
        "invalid_taxid_count": values["invalid_taxid_count"],
        "uniref_hit": values["uniref_hit"],
        "uhgp90_hit": "uhgp90" in references,
        "uniref_search_complete": bool(search_complete),
        "uhgp_search_complete": bool(search_complete),
        "host_crap_present": bool({"human", "crap"}.intersection(references)),
        "host_crap_search_complete": bool(search_complete),
        "status": result_status(
            search_complete=search_complete,
            taxonomy_complete=values["taxonomy_complete"],
            has_hits=values["uniref_hit"],
        ),
    }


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


def _entity_evidence(  # noqa: PLR0913 -- explicit bounded scientific stages
    entities: Path, factored: dict, entity_key: str, output: Path, suffix: str, work: Path, memory_bytes: int
) -> Path:
    value = "taxid" if suffix == "taxa" else "reference"
    key_type = pa.string() if entity_key == "norm" else pa.int64()
    schema = pa.schema([(entity_key, key_type), (value, pa.int64() if suffix == "taxa" else pa.string())])
    projections = []
    for level, original_join, evidence_join in (
        ("norm", "norm", "norm"),
        ("form", "form_id", "form_id"),
        ("query", "bag_key", "query_id"),
    ):
        entity_join = original_join
        if entity_key == "norm" and level != "norm":
            left = factored["population_forms" if level == "form" else "population_bags"]
            entity_join = "form_id" if level == "form" else "query_id"
        else:
            left = entities
        names = {entity_key: entity_key, entity_join: entity_join}
        left = query_io.project(left, work / f"{entity_key}.{suffix}.{level}.left.parquet", names)
        left = _sort(left, work / f"{entity_key}.{suffix}.{level}.ordered.parquet", (entity_join,), memory_bytes)
        right = query_io.project(
            factored[f"{level}_{suffix}"],
            work / f"{entity_key}.{suffix}.{level}.right.parquet",
            {evidence_join: "evidence_key", value: value},
        )
        projections.append(
            files.merge_join(
                query_io.relation(left, (entity_join,)),
                query_io.relation(right, ("evidence_key",)),
                (entity_join,),
                ("evidence_key",),
                schema,
                memory_bytes=memory_bytes,
            )
        )
    files.sort_relation(
        (batch for stream in projections for batch in stream),
        schema,
        tuple(schema.names),
        output,
        memory_bytes=memory_bytes,
        unique=True,
    )
    return output


def _outcome_rows(  # noqa: PLR0913 -- explicit bounded scientific stages
    population: Path,
    key: str,
    taxa: Path,
    presence: Path,
    attribution: taxonomy_io.TaxonomySummary,
    *,
    completeness: dict | None = None,
) -> Iterator[dict]:
    schema = pa.schema(
        [
            pq.read_schema(taxa).field(key),
            ("min_rank", pa.int64()),
            ("max_rank", pa.int64()),
            ("invalid_count", pa.int64()),
            ("hit_count", pa.int64()),
        ]
    )

    def ranked() -> Iterator[pa.Table]:
        for batch in files.scan_batches(taxa, columns=[key, "taxid"]):
            ranks = attribution.ranks(batch.column("taxid"))
            yield pa.Table.from_arrays(
                [
                    batch.column(key),
                    ranks,
                    ranks,
                    pc.cast(pc.is_null(ranks), pa.int64()),
                    pa.repeat(1, len(batch)),
                ],
                schema=schema,
            )

    numeric = iter(
        row
        for batch in _aggregate_batches(
            ranked(),
            (key,),
            schema,
            {"min_rank": "min", "max_rank": "max", "invalid_count": "sum", "hit_count": "sum"},
        )
        for row in batch.to_pylist()
    )
    refs = iter(groupby(files.scan_rows(presence), key=lambda row: row[key]))
    next_taxa, next_refs = next(numeric, None), next(refs, None)
    empty = attribution.assessment(None, None, 0, 0)
    for row in files.scan_rows(population):
        identity_key = row[key]
        values = empty
        references = set()
        if next_taxa is not None and next_taxa[key] == identity_key:
            values = attribution.assessment(
                next_taxa["min_rank"], next_taxa["max_rank"], next_taxa["invalid_count"], next_taxa["hit_count"]
            )
            next_taxa = next(numeric, None)
        if next_refs is not None and next_refs[0] == identity_key:
            references = {record["reference"] for record in next_refs[1]}
            next_refs = next(refs, None)
        complete = row["search_complete"]
        if completeness is not None:
            complete = completeness[identity_key]
        yield {**row, **_outcome(values, references, search_complete=complete)}
    if next_taxa is not None or next_refs is not None:
        raise ValueError("Evidence lies outside the prepared population")


def _membership_file(preparation: dict, work: Path, memory_bytes: int) -> Path:
    schema = pa.schema(
        [("sample", pa.string()), ("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]
    )

    def values() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in files.scan_batches(_file(preparation, "owners"), columns=["sample", "norm", "source"]):
            table = pa.Table.from_batches([batch])
            yield pa.table(
                {
                    "sample": table["sample"],
                    "norm": table["norm"],
                    "catalogue": pc.equal(table["source"], "catalogue"),
                    "appended": pc.equal(table["source"], "appended"),
                },
                schema=schema,
            )

    files.sort_relation(
        values(), schema, ("sample", "norm"), work / "memberships.ordered.parquet", memory_bytes=memory_bytes
    )
    _aggregate(
        work / "memberships.ordered.parquet",
        work / "memberships.aggregated.parquet",
        ("sample", "norm"),
        schema,
        {"catalogue": "max", "appended": "max"},
    )
    return work / "memberships.aggregated.parquet"


def _summarize_file(path: Path, summary: Counter[str]) -> int:
    """Count published statuses and flags without decoding owner rows to Python."""
    count = 0
    flags = (
        "population_coverage_complete",
        "search_complete",
        "taxonomy_complete",
        "uniref_hit",
        "uhgp90_hit",
        "host_crap_present",
    )
    for batch in files.scan_batches(path, columns=["status", *flags]):
        count += len(batch)
        summary["rows"] += len(batch)
        for value in pc.value_counts(batch.column("status")).to_pylist():
            summary[f"status:{value['values']}"] += value["counts"]
        for name in flags:
            positive = pc.sum(pc.cast(pc.fill_null(batch.column(name), fill_value=False), pa.int64())).as_py() or 0
            if positive:
                summary[f"{name}:true"] += positive
            if positive != len(batch):
                summary[f"{name}:false"] += len(batch) - positive
    return count


def _write_outputs(  # noqa: PLR0913 -- explicit bounded scientific stages
    preparation: dict,
    factored: dict,
    output: Path,
    progress: Callable | query_io._Progress | _Progress,
    *,
    owner_evidence: dict | None = None,
    memory_gb: int = 1,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    memory_bytes = memory_gb * 1024**3
    with TemporaryDirectory(prefix="package-output-files-") as temporary, ExitStack() as resources:
        work = Path(temporary)
        for suffix in ("taxa", "presence"):
            if owner_evidence is None:
                _entity_evidence(
                    factored["population_norms"],
                    factored,
                    "norm",
                    work / f"peptide_{suffix}.parquet",
                    suffix,
                    work,
                    memory_bytes,
                )
            else:
                value = "taxid" if suffix == "taxa" else "reference"
                mapping = query_io.project(
                    _file(preparation, "owners"),
                    work / f"owner.{suffix}.norm.keys.parquet",
                    {"owner_id": "mapped_owner_id", "norm": "norm"},
                )
                mapping = _sort(
                    mapping, work / f"owner.{suffix}.norm.ordered.parquet", ("mapped_owner_id",), memory_bytes
                )
                schema = pa.schema([("norm", pa.string()), (value, pa.int64() if suffix == "taxa" else pa.string())])
                joined = files.merge_join(
                    query_io.relation(owner_evidence[f"owner_{suffix}"], ("owner_id",)),
                    query_io.relation(mapping, ("mapped_owner_id",)),
                    ("owner_id",),
                    ("mapped_owner_id",),
                    schema,
                    memory_bytes=memory_bytes,
                )
                files.sort_relation(
                    joined,
                    schema,
                    tuple(schema.names),
                    work / f"peptide_{suffix}.parquet",
                    memory_bytes=memory_bytes,
                    unique=True,
                )
            if owner_evidence is None:
                _entity_evidence(
                    factored["groups"],
                    factored,
                    "group_id",
                    work / f"group_{suffix}.parquet",
                    suffix,
                    work,
                    memory_bytes,
                )
        attribution = resources.enter_context(
            taxonomy_io.TaxonomySummary(
                preparation,
                [
                    work / "peptide_taxa.parquet",
                    work / "group_taxa.parquet" if owner_evidence is None else owner_evidence["owner_taxa"],
                ],
                work,
                memory_bytes,
            )
        )
        if owner_evidence is None:
            group_schema = pa.schema(
                [("form_id", pa.int64()), ("bag_key", pa.int64()), ("bag_status", pa.string()), *OUTCOME_FIELDS]
            )
            files.write_rows(
                work / "group_outcomes.raw.parquet",
                group_schema,
                _outcome_rows(
                    factored["groups"],
                    "group_id",
                    work / "group_taxa.parquet",
                    work / "group_presence.parquet",
                    attribution,
                ),
            )
            groups = work / "group_outcomes.raw.parquet"
            owners_schema = pa.schema([*query_io.OWNER_SCHEMA, ("bag_key", pa.int64())])
            files.write_batches(
                work / "owners.raw.parquet",
                owners_schema,
                (
                    pa.Table.from_batches([batch]).append_column(
                        "bag_key", pc.fill_null(batch.column("bag_query_id"), -1)
                    )
                    for batch in files.scan_batches(_file(preparation, "owners"))
                ),
            )
            owners = _sort(
                work / "owners.raw.parquet",
                work / "owners.ordered.parquet",
                ("form_id", "bag_key", "bag_status"),
                memory_bytes,
            )
            groups = query_io.project(
                groups,
                work / "groups.join.parquet",
                {
                    "form_id": "group_form_id",
                    "bag_key": "group_bag_key",
                    "bag_status": "group_bag_status",
                    **{name: name for name, _ in OUTCOME_FIELDS},
                },
            )
            joined = files.merge_join(
                query_io.relation(owners, ("form_id", "bag_key", "bag_status")),
                query_io.relation(groups, ("group_form_id", "group_bag_key", "group_bag_status")),
                ("form_id", "bag_key", "bag_status"),
                ("group_form_id", "group_bag_key", "group_bag_status"),
                OWNER_SCHEMA,
                memory_bytes=memory_bytes,
            )
            files.sort_relation(
                joined, OWNER_SCHEMA, ("owner_id",), output / "owner_outcomes.parquet", memory_bytes=memory_bytes
            )
            owner_rows = None
        else:
            owners = _sort(
                _file(preparation, "owners"), work / "owners.population.parquet", ("owner_id",), memory_bytes
            )
            schema = pa.schema([*query_io.OWNER_SCHEMA, ("search_complete", pa.bool_())])
            complete = factored.get("owner_completeness")
            if complete is None:
                files.write_rows(
                    work / "owners.complete.parquet",
                    schema,
                    (
                        {**row, "search_complete": row["bag_status"] != "unsearchable"}
                        for row in files.scan_rows(owners)
                    ),
                )
            else:
                complete = query_io.project(
                    complete,
                    work / "completeness.keys.parquet",
                    {"owner_id": "complete_owner_id", "search_complete": "search_complete"},
                )
                _join_files(
                    owners,
                    complete,
                    ("owner_id",),
                    ("complete_owner_id",),
                    schema,
                    work / "owners.complete.parquet",
                    memory_bytes,
                )
            owner_rows = _outcome_rows(
                work / "owners.complete.parquet",
                "owner_id",
                owner_evidence["owner_taxa"],
                owner_evidence["owner_presence"],
                attribution,
            )
        owner_summary, peptide_summary = Counter(), Counter()
        if owner_rows is None:
            owners = _summarize_file(output / "owner_outcomes.parquet", owner_summary)
            _emit(progress, "Wrote {:,} owners", owners, stage=True)
        else:
            owners = _write_rows(
                output / "owner_outcomes.parquet",
                OWNER_SCHEMA,
                owner_rows,
                lambda *a, **kw: _emit(progress, *a, **kw),
                "owners",
                owner_summary,
            )
        peptide_rows = _outcome_rows(
            factored["population_norms"],
            "norm",
            work / "peptide_taxa.parquet",
            work / "peptide_presence.parquet",
            attribution,
        )
        peptides = _write_rows(
            output / "peptide_maps.parquet",
            PEPTIDE_SCHEMA,
            peptide_rows,
            lambda *a, **kw: _emit(progress, *a, **kw),
            "peptides",
            peptide_summary,
        )
        membership_file = _membership_file(preparation, work, memory_bytes)
        memberships = files.write_batches(
            output / "memberships.parquet",
            MEMBERSHIP_SCHEMA,
            files.scan_batches(membership_file, schema=MEMBERSHIP_SCHEMA),
        )
        _emit(progress, "Wrote {:,} memberships", memberships, stage=True)

    if owners != preparation["population"]["owners"] or peptides != preparation["population"]["norms"]:
        raise ValueError("Reduction lost owners or peptide denominators")
    return {
        "owners": owners,
        "peptides": peptides,
        "memberships": memberships,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
    }


def _execute(  # noqa: PLR0913 -- explicit stage inputs
    preparation: dict,
    scan: dict,
    checks: _Identities,
    work: Path,
    progress: Callable | query_io._Progress | _Progress,
    memory_gb: int,
    *,
    threads: int = 1,
) -> dict:
    timing = {}
    start = time.perf_counter()
    evidence = _ingest(
        scan, checks, work, progress, memory_gb, query_path=_file(preparation, "queries"), threads=threads
    )
    timing["ingest_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    factored = _factor(preparation, evidence, work, memory_gb, progress)
    timing["factor_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    result = _write_outputs(preparation, factored, work / "results", progress, memory_gb=memory_gb)
    timing["attribution_output_seconds"] = time.perf_counter() - start
    return {**result, "raw_hit_count": evidence["raw_count"], "timing": timing}


def reduce(  # noqa: PLR0913 -- explicit bounded scientific stages
    prepared: Path,
    scan_output: Path,
    output: Path,
    progress_seconds: float = 60.0,
    *,
    memory_gb: int = 1,
    scratch_root: Path | None = None,
    threads: int = 1,
) -> dict:
    """Reduce a complete package scan through typed files under a bounded working budget."""
    if memory_gb < 1 or threads < 1:
        raise ValueError("Memory and worker limits must be positive")
    started = time.perf_counter()
    progress = _Progress(progress_seconds)
    checks = _Identities()
    preparation, scan, preparation_identity, scan_identity = _validate_manifests(prepared, scan_output, checks)
    coverage = query_coverage(checks.check(preparation["files"]["queries.parquet"], digest=True))
    if scan["query_coverage"] != coverage:
        raise ValueError("Scan query coverage differs from the prepared files")
    population = _validate_prepared_files(preparation, checks, memory_gb, checked_query_coverage=coverage)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Reduction output must be new or empty")
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
    old_threads = pa.cpu_count()
    pa.set_cpu_count(threads)
    try:
        with TemporaryDirectory(prefix="package-reduction-files-", dir=scratch_root) as temporary:
            work = Path(temporary)
            result = _execute(preparation, scan, checks, work, progress, memory_gb, threads=threads)
            checks.recheck()
            outputs = {}
            for name in ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet"):
                source = work / "results" / name
                expected = identity(source)
                files._publish(source, output / name, exclusive=True)
                outputs[name] = identity(output / name)
                if outputs[name]["sha256"] != expected["sha256"]:
                    raise ValueError(f"Result copy changed: {name}")
    finally:
        pa.set_cpu_count(old_threads)
    checks.recheck()
    report = {
        **result,
        "schema": "package_mapping_reduction/v1",
        "scientific_model": MODEL,
        "policy": POLICY,
        "complete": True,
        "execution_complete": True,
        "search_complete": result["peptide_summary"].get("search_complete:false", 0) == 0,
        "preparation": preparation_identity,
        "scan": scan_identity,
        "references": preparation["references"],
        "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
        "population": population,
        "raw_shards_retained": True,
        "files": outputs,
        "producers": {
            "reducer": identity(__file__),
            "file_relations": identity(files.__file__),
            "taxonomy_summary": identity(taxonomy_io.__file__),
            "taxonomy_sources": identity(result_status.__code__.co_filename),
            "query_coverage": identity(query_coverage.__code__.co_filename),
        },
        "execution": {"pyarrow": pa.__version__, "threads": threads, "memory_gb": memory_gb},
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output / "REDUCTION.json", report)
    progress(
        "Published complete reduction of {:,} owners and {:,} peptides",
        result["owners"],
        result["peptides"],
        stage=True,
    )
    return report
