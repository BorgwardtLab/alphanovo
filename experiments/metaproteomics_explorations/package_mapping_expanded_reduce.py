"""Attribute depth-two/three expansions without changing frozen baseline ownership.

Input contract: expanded PREPARATION binds source_preparation/source_scan, sources,
bag_completeness, query_groups, groups (queries, query_coverage, cached,
cached_rows, generated_counts), references, population, policy and producers.
Expanded SCAN binds that preparation and groups of {group, scan, work} identities.
Group scans retain the shared scanner's full partition grid and completion markers.
Cached aliases contain expanded_query_id/old_query_id; source/depth are encoded in
the expanded ID, never inferred by joining an old exact query onto its owners.

Baseline outcomes are recomputed from the immutable original graph and full scan;
a historical reduction is optional provenance, not a source of scientific state.
Only outcomes become incomplete: original owner bag_status is never rewritten.
"""

# Explicit stage inputs keep coverage, ownership and resource bounds reviewable.
# ruff: noqa: PLR0913

import hashlib
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as preparation_io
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
_COUNT_KEYS = ("total", "sequence", "bag", "searchable", "unsearchable")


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
    query_path = checks.check(base["files"]["queries.parquet"], digest=True)
    if (
        preparation.get("source_files") != base["files"]
        or scanner.query_coverage(query_path) != base_scan["query_coverage"]
    ):
        raise ValueError("Baseline query coverage or ownership files changed")
    serial._validate_prepared_files(base, checks)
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
        if work.get("queries") != group["queries"]:
            raise ValueError("Expanded group query file mismatch")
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
        checks.check(group["queries"], digest=True)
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
        "files": base["files"],
        "sources": sources,
        "completeness": completeness,
        "groups": validated,
    }


def _relation(path: Path, keys: tuple[str, ...]) -> relations.Relation:
    return relations.Relation((Path(path),), pq.read_schema(path), keys, pq.ParquetFile(path).metadata.num_rows)


def _sorted(
    path: Path, work: Path, keys: tuple[str, ...], memory_gb: int, *, unique: bool = False
) -> relations.Relation:
    return relations.external_sort(path, work, keys, memory_bytes=memory_gb * 1024**3 // 3, unique=unique)


def _baseline(
    inputs: dict,
    checks: serial._Identities,
    work: Path,
    progress: queries._Progress,
    memory_gb: int,
    *,
    threads: int = 1,
) -> dict:
    expected = preparation_io._source_rows(inputs["base"], work, memory_gb)
    observed = (tuple(row[name] for name in _SOURCE_SCHEMA.names) for row in relations.scan_rows(inputs["sources"]))
    for left, right in zip_longest(expected, observed):
        if left != right:
            raise ValueError("Expanded sources differ from the complete deterministic baseline source population")
    source_count = inputs["preparation"]["source_counts"]["total"]
    if source_count >= 1 << 31:
        raise ValueError("Expanded source ID cannot be encoded in signed int64")
    first_bag = inputs["preparation"]["source_counts"]["sequence"] + 1
    expected_source = first_bag
    for row in relations.scan_rows(inputs["completeness"]):
        if (
            row["source_id"] != expected_source
            or row["first_unsearchable_depth"] is None
            or not 0 <= row["first_unsearchable_depth"] <= 3
        ):
            raise ValueError("Expanded bag completeness does not cover exactly the original bags")
        expected_source += 1
    if expected_source != source_count + 1:
        raise ValueError("Expanded bag completeness does not cover exactly the original bags")
    return concurrent._ingest(
        inputs["base_scan"],
        checks,
        work,
        progress,
        memory_gb,
        query_path=Path(inputs["files"]["queries.parquet"]["path"]),
        threads=threads,
    )


def _cached_queries(group: dict, inputs: dict, work: Path, memory_gb: int) -> Path:
    previous, count = 0, 0
    for batch in relations.scan_batches(Path(group["cached"]["path"]), schema=_CACHED_SCHEMA):
        ids = batch.column("expanded_query_id").to_numpy(zero_copy_only=False)
        if (
            batch.column("old_query_id").null_count
            or pc.any(pc.less_equal(batch.column("old_query_id"), 0)).as_py()
            or batch.column("expanded_query_id").null_count
            or (len(ids) and (ids[0] <= previous or (ids[1:] <= ids[:-1]).any()))
        ):
            raise ValueError("Duplicate or invalid cached alias")
        count += len(ids)
        if len(ids):
            previous = ids[-1]
    if count != group["cached_rows"]:
        raise ValueError("Cached alias row count mismatch")
    cached = _sorted(Path(group["cached"]["path"]), work / "cached_by_old.parquet", ("old_query_id",), memory_gb)
    original = Path(inputs["base"]["files"]["queries.parquet"]["path"])
    old = _relation(original, ("query_id",))
    joined_schema = pa.schema([*cached.schema, *list(preparation_io.QUERY_SCHEMA)[1:]])
    stream = relations.merge_join(
        cached, old, ("old_query_id",), ("query_id",), joined_schema, how="left", memory_bytes=memory_gb * 1024**3 // 3
    )

    def batches() -> Iterator[pa.RecordBatch]:
        for batch in stream:
            if (
                pc.any(pc.is_null(batch.column("kind"))).as_py()
                or pc.any(pc.invert(pc.fill_null(batch.column("searchable"), fill_value=False))).as_py()
            ):
                raise ValueError("Cached alias does not point to a searchable baseline query")
            yield pa.RecordBatch.from_arrays(
                [
                    batch.column("expanded_query_id"),
                    batch.column("kind"),
                    batch.column("value"),
                    batch.column("searchable"),
                ],
                schema=preparation_io.QUERY_SCHEMA,
            )

    path = work / "cached_queries.parquet"
    count = relations.write_batches(path, preparation_io.QUERY_SCHEMA, batches())
    if count != group["cached_rows"]:
        raise ValueError("Cached alias row count mismatch")
    return path


def _import_group(group: dict, inputs: dict, work: Path, memory_gb: int) -> dict:
    original = Path(group["queries"]["path"])
    if scanner.query_coverage(original) != group["query_coverage"]:
        raise ValueError("Expanded group query coverage changed")
    cached = _cached_queries(group, inputs, work, memory_gb)
    aliases = relations.external_sort(
        [original, cached],
        work / "aliases.parquet",
        ("query_id",),
        schema=preparation_io.QUERY_SCHEMA,
        memory_bytes=memory_gb * 1024**3 // 3,
    )
    observed = preparation_io._counts()
    sequence_count = inputs["preparation"]["source_counts"]["sequence"]
    source_count = inputs["preparation"]["source_counts"]["total"]
    path = work / "incomplete.parquet"

    def validate_rows() -> Iterator[dict]:
        previous, previous_incomplete = None, 0
        for batch in relations.scan_batches(aliases):
            preparation_io._batch_counts(observed, batch)
            ids = batch.column("query_id").to_numpy(zero_copy_only=False)
            if not len(ids):
                continue
            source, depth, ordinal = ids >> 32, (ids >> 30) & 3, ids & ((1 << 30) - 1)
            sequence = pc.equal(batch.column("kind"), "sequence").to_numpy(zero_copy_only=False)
            searchable = batch.column("searchable").to_numpy(zero_copy_only=False)
            if (
                np.any(source < 1)
                or np.any(source > source_count)
                or np.any(sequence != (source <= sequence_count))
                or np.any((source - 1) % group["_query_groups"] != group["group"])
                or np.any(depth < 1)
                or np.any(depth > 3)
                or np.any(sequence & ((depth < 2) | ~searchable))
            ):
                raise ValueError("Expanded alias has invalid source/kind/depth/group encoding")
            prefixes = ids >> 30
            new_prefix = np.concatenate(
                ([previous is None or prefixes[0] != previous >> 30], prefixes[1:] != prefixes[:-1])
            )
            predecessors = np.concatenate(([previous if previous is not None else 0], ids[:-1]))
            if (
                np.any(ordinal[new_prefix] != 0)
                or np.any(ids[~new_prefix] != predecessors[~new_prefix] + 1)
                or np.any(ids[1:] <= ids[:-1])
                or (previous is not None and ids[0] <= previous)
            ):
                raise ValueError("Expanded source/depth ordinal coverage is duplicated or not contiguous")
            previous = int(ids[-1])
            bad_sources, first = np.unique(source[~searchable], return_index=True)
            bad_depths = depth[~searchable][first]
            for source_id, first_depth in zip(bad_sources, bad_depths, strict=True):
                if source_id > previous_incomplete:
                    yield {"source_id": int(source_id), "first_unsearchable_depth": int(first_depth)}
                    previous_incomplete = int(source_id)
        if observed != group["generated_counts"]:
            raise ValueError("Expanded generated alias census differs from preparation")

    relations.write_rows(path, _COMPLETENESS_SCHEMA, validate_rows())
    return {"aliases": aliases.paths[0], "incomplete": path}


def _project_evidence(evidence: dict, inputs: dict, work: Path, memory_gb: int) -> dict:
    result = {}
    budget = memory_gb * 1024**3 // 3
    sources = _relation(inputs["sources"], ("source_id",))
    for suffix, value, datatype in (("taxa", "taxid", pa.int64()), ("presence", "reference", pa.string())):
        schema = pa.schema([("source_id", pa.int64()), ("depth", pa.int32()), (value, datatype)])

        def batches(
            path: Path = Path(evidence[f"query_{suffix}"]), schema: pa.Schema = schema
        ) -> Iterator[pa.RecordBatch]:
            for batch in relations.scan_batches(path):
                ids = batch.column("query_id").to_numpy(zero_copy_only=False)
                yield pa.RecordBatch.from_arrays(
                    [pa.array(ids >> 32), pa.array((ids >> 30) & 3, type=pa.int32()), batch.column(value)],
                    schema=schema,
                )

        aliases = relations.sort_relation(
            batches(), schema, ("source_id",), work / f"{suffix}_by_source.parquet", memory_bytes=budget
        )
        joined_schema = pa.schema([*schema, *list(_SOURCE_SCHEMA)[1:]])
        stream = relations.merge_join(
            aliases, sources, ("source_id",), ("source_id",), joined_schema, how="left", memory_bytes=budget
        )
        norm_schema = pa.schema([("norm", pa.string()), ("depth", pa.int32()), (value, datatype)])
        bag_schema = pa.schema([("query_id", pa.int64()), ("depth", pa.int32()), (value, datatype)])
        with TemporaryDirectory(prefix="expanded-source-projection-") as directory:
            private = Path(directory)
            norm, bag = private / "norm.parquet", private / "bag.parquet"
            with (
                pq.ParquetWriter(norm, norm_schema, compression="zstd") as nw,
                pq.ParquetWriter(bag, bag_schema, compression="zstd") as bw,
            ):
                for batch in stream:
                    if pc.any(pc.is_null(batch.column("kind"))).as_py():
                        raise ValueError("Expanded positive query has no generating source")
                    for kind, writer, target_schema, key in (
                        ("sequence", nw, norm_schema, "value"),
                        ("bag", bw, bag_schema, "original_bag_query_id"),
                    ):
                        selected = batch.filter(pc.equal(batch.column("kind"), kind))
                        writer.write_batch(
                            pa.RecordBatch.from_arrays(
                                [selected.column(key), selected.column("depth"), selected.column(value)],
                                schema=target_schema,
                            )
                        )
            for level, path, target_schema in (("norm", norm, norm_schema), ("bag", bag, bag_schema)):
                output = work / f"{level}_{suffix}.parquet"
                relations.external_sort(path, output, tuple(target_schema.names), memory_bytes=budget, unique=True)
                result[f"{level}_{suffix}"] = output
    return result


def _group(
    group: dict,
    scan: dict,
    inputs: dict,
    baseline: dict,
    checks: serial._Identities,
    work: Path,
    progress: queries._Progress,
    memory_gb: int,
    *,
    threads: int = 1,
) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    metadata = _import_group(group, inputs, work, memory_gb)
    fresh = concurrent._ingest(
        scan, checks, work / "fresh", progress, memory_gb, query_path=Path(group["queries"]["path"]), threads=threads
    )
    cached = _sorted(Path(group["cached"]["path"]), work / "cached_evidence_keys.parquet", ("old_query_id",), memory_gb)
    evidence = {}
    for suffix, value in (("taxa", "taxid"), ("presence", "reference")):
        old_path = Path(baseline[f"query_{suffix}"])
        old = _relation(old_path, ("query_id",))
        join_schema = pa.schema([*cached.schema, old.schema.field(value)])
        joined = relations.merge_join(
            cached, old, ("old_query_id",), ("query_id",), join_schema, memory_bytes=memory_gb * 1024**3 // 3
        )
        target = pa.schema([("query_id", pa.int64()), old.schema.field(value)])
        projected = (
            pa.RecordBatch.from_arrays([batch.column("expanded_query_id"), batch.column(value)], schema=target)
            for batch in joined
        )
        cached_path = work / f"cached_{suffix}.parquet"
        relations.write_batches(cached_path, target, projected)
        output = work / f"query_{suffix}.parquet"
        relations.external_sort(
            [Path(fresh[f"query_{suffix}"]), cached_path],
            output,
            tuple(target.names),
            schema=target,
            memory_bytes=memory_gb * 1024**3 // 3,
            unique=True,
        )
        evidence[f"query_{suffix}"] = output
    return {
        **_project_evidence(evidence, inputs, work, memory_gb),
        "incomplete": metadata["incomplete"],
        "raw_hit_count": fresh["raw_count"],
        "cached_aliases": group["cached_rows"],
        "generated_counts": group["generated_counts"],
    }


def _owner_completeness(inputs: dict, work: Path, depth: int, memory_gb: int) -> Path:
    sources_schema = pa.schema([("bag_query_id", pa.int64()), ("source_id", pa.int64())])

    def bags() -> Iterator[pa.RecordBatch]:
        for batch in relations.scan_batches(inputs["sources"]):
            selected = batch.filter(pc.equal(batch.column("kind"), "bag"))
            yield pa.RecordBatch.from_arrays(
                [selected.column("original_bag_query_id"), selected.column("source_id")], schema=sources_schema
            )

    budget = memory_gb * 1024**3 // 3
    sources = relations.sort_relation(
        bags(), sources_schema, ("source_id",), work / "bags_by_source.parquet", memory_bytes=budget
    )
    completeness = _relation(inputs["completeness"], ("source_id",))
    schema = pa.schema([*sources_schema, _COMPLETENESS_SCHEMA.field("first_unsearchable_depth")])
    joined = relations.merge_join(sources, completeness, ("source_id",), ("source_id",), schema, memory_bytes=budget)
    bag_depth = relations.sort_relation(
        joined, schema, ("bag_query_id",), work / "bag_depth.parquet", memory_bytes=budget
    )
    owners_path = Path(inputs["files"]["owners.parquet"]["path"])
    owner_schema = pa.schema(
        [pq.read_schema(owners_path).field(name) for name in ("owner_id", "bag_query_id", "bag_status")]
    )
    owners = relations.sort_relation(
        relations.scan_batches(owners_path, columns=owner_schema.names),
        owner_schema,
        ("bag_query_id",),
        work / "owners_by_bag.parquet",
        memory_bytes=budget,
    )
    schema = pa.schema([*owner_schema, pa.field("first_unsearchable_depth", pa.int32())])
    joined = relations.merge_join(
        owners, bag_depth, ("bag_query_id",), ("bag_query_id",), schema, how="left", memory_bytes=budget
    )
    target_schema = pa.schema([("owner_id", pa.int64()), ("search_complete", pa.bool_())])

    def flags() -> Iterator[pa.RecordBatch]:
        for batch in joined:
            first = pc.fill_null(batch.column("first_unsearchable_depth"), 0)
            incomplete = pc.and_(pc.greater_equal(first, 1), pc.less_equal(first, depth))
            complete = pc.and_(pc.not_equal(batch.column("bag_status"), "unsearchable"), pc.invert(incomplete))
            yield pa.RecordBatch.from_arrays([batch.column("owner_id"), complete], schema=target_schema)

    result = relations.sort_relation(
        flags(), target_schema, ("owner_id",), work / "owner_completeness.parquet", memory_bytes=budget
    )
    return result.paths[0]


def _write_depth(
    inputs: dict,
    baseline: dict,
    groups: list[dict],
    depth: int,
    directory: Path,
    work: Path,
    memory_gb: int,
    progress: queries._Progress,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    evidence, extra = {}, {}
    budget = memory_gb * 1024**3 // 3
    for suffix, value in (("taxa", "taxid"), ("presence", "reference")):
        base_path = Path(baseline[f"query_{suffix}"])
        target = pq.read_schema(base_path)

        def bag_batches() -> Iterator[pa.RecordBatch]:
            yield from relations.scan_batches(base_path)
            for group in groups:
                for batch in relations.scan_batches(Path(group[f"bag_{suffix}"])):
                    yield batch.filter(pc.less_equal(batch.column("depth"), depth)).select(target.names)

        output = work / f"query_{suffix}.parquet"
        relations.sort_relation(bag_batches(), target, tuple(target.names), output, memory_bytes=budget, unique=True)
        evidence[f"query_{suffix}"] = output
        norm_schema = pa.schema([("norm", pa.string()), target.field(value)])

        def norm_batches() -> Iterator[pa.RecordBatch]:
            for group in groups:
                for batch in relations.scan_batches(Path(group[f"norm_{suffix}"])):
                    yield batch.filter(pc.less_equal(batch.column("depth"), depth)).select(norm_schema.names)

        output = work / f"extra_norm_{suffix}.parquet"
        relations.sort_relation(
            norm_batches(), norm_schema, tuple(norm_schema.names), output, memory_bytes=budget, unique=True
        )
        extra[f"norm_{suffix}"] = output
    completeness = _owner_completeness(inputs, work, depth, memory_gb)
    factored = concurrent._factor(
        inputs["base"],
        evidence,
        work / "factor",
        memory_gb,
        progress,
        extra_norm_evidence=extra,
        owner_completeness=completeness,
    )
    result = concurrent._write_outputs(inputs["base"], factored, directory, progress, memory_gb=memory_gb)
    return {
        **result,
        "depth": depth,
        "search_complete": result["peptide_summary"].get("search_complete:false", 0) == 0,
        "files": {name: runner.identity(directory / name) for name in concurrent.OUTPUT_NAMES},
    }


def _paired_output_batches(
    before: Path, after: Path, schema: pa.Schema, columns: list[str], message: str
) -> Iterator[tuple[pa.RecordBatch, pa.RecordBatch]]:
    """Align sorted exports without assuming matching Parquet row-group boundaries."""
    with pq.ParquetFile(before) as left, pq.ParquetFile(after) as right:
        for parquet in (left, right):
            if not parquet.schema_arrow.equals(schema, check_metadata=False):
                raise ValueError("Expanded comparison output schema changed")
        if left.metadata.num_rows != right.metadata.num_rows:
            raise ValueError(message)
        first = iter(left.iter_batches(batch_size=serial.BATCH_SIZE, columns=columns, use_threads=False))
        second = iter(right.iter_batches(batch_size=serial.BATCH_SIZE, columns=columns, use_threads=False))
        a, b = next(first, None), next(second, None)
        a_offset = b_offset = consumed = 0
        while a is not None and b is not None:
            size = min(a.num_rows - a_offset, b.num_rows - b_offset)
            if size:
                consumed += size
                yield a.slice(a_offset, size), b.slice(b_offset, size)
            a_offset += size
            b_offset += size
            if a_offset == a.num_rows:
                a, a_offset = next(first, None), 0
            if b_offset == b.num_rows:
                b, b_offset = next(second, None), 0
        if a is not None or b is not None or consumed != left.metadata.num_rows:
            raise ValueError(message)


def _equal_with_nulls(before: pa.Array, after: pa.Array) -> pa.Array:
    return pc.or_(
        pc.fill_null(pc.equal(before, after), fill_value=False), pc.and_(pc.is_null(before), pc.is_null(after))
    )


def _population_order(batch: pa.RecordBatch, key: str, previous: int | str | None) -> int | str:
    values = batch.column(key)
    if values.null_count:
        raise ValueError("Null output population key")
    first, last = values[0].as_py(), values[-1].as_py()
    earlier, later = values.slice(0, len(values) - 1), values.slice(1)
    if first == previous or pc.any(pc.equal(earlier, later)).as_py():
        raise ValueError("Duplicate output population key")
    if (previous is not None and first < previous) or pc.any(pc.greater(earlier, later)).as_py():
        raise ValueError("Expanded comparison population keys are not ordered")
    return last


def _comparison_conditions(before: pa.RecordBatch, after: pa.RecordBatch) -> dict[str, pa.Array]:
    names = ("uniref_hit", "uhgp90_hit", "host_crap_present", "search_complete", "taxonomy_complete")
    if any(batch.column(name).null_count for batch in (before, after) for name in names):
        raise ValueError("Null evidence or completeness flag in expanded comparison")
    old_hit, new_hit = before.column("uniref_hit"), after.column("uniref_hit")
    old_search, new_search = before.column("search_complete"), after.column("search_complete")
    new_taxonomy = after.column("taxonomy_complete")
    gain = pc.and_(pc.invert(old_hit), new_hit)
    resolved = pc.and_(new_search, new_taxonomy)
    losses = [pc.and_(before.column(name), pc.invert(after.column(name))) for name in names[:3]]
    losses.append(pc.and_(pc.invert(old_search), new_search))
    if any(pc.any(condition).as_py() for condition in losses):
        raise ValueError("Expanded evidence/completeness is not monotonic")
    return {
        "uniref_rescues": gain,
        "fully_resolved_uniref_rescues": pc.and_(gain, resolved),
        "incomplete_uniref_rescues": pc.and_(gain, pc.invert(resolved)),
        "search_incomplete_uniref_rescues": pc.and_(gain, pc.invert(new_search)),
        "taxonomy_incomplete_uniref_rescues": pc.and_(gain, pc.invert(new_taxonomy)),
        "uhgp90_rescues": pc.and_(pc.invert(before.column("uhgp90_hit")), after.column("uhgp90_hit")),
        "host_crap_gains": pc.and_(pc.invert(before.column("host_crap_present")), after.column("host_crap_present")),
        "known_hit_lca_changed": pc.invert(
            _equal_with_nulls(before.column("known_hit_lca"), after.column("known_hit_lca"))
        ),
        "all_hit_lca_changed": pc.invert(_equal_with_nulls(before.column("all_hit_lca"), after.column("all_hit_lca"))),
        "search_became_incomplete": pc.and_(old_search, pc.invert(new_search)),
        "fully_resolved_after": resolved,
        "incomplete_after": pc.invert(resolved),
    }


_TRANSITION_COLUMNS = (
    "before",
    "after",
    "before_search_complete",
    "after_search_complete",
    "before_taxonomy_complete",
    "after_taxonomy_complete",
)
_TRANSITION_FIELDS = ("status", "known_hit_rank", "all_hit_rank")


def _add_transitions(before: pa.RecordBatch, after: pa.RecordBatch, counters: dict[str, Counter]) -> None:
    flags = [
        before.column("search_complete"),
        after.column("search_complete"),
        before.column("taxonomy_complete"),
        after.column("taxonomy_complete"),
    ]
    weight = pa.repeat(pa.scalar(1, type=pa.int64()), before.num_rows)
    for field in _TRANSITION_FIELDS:
        table = pa.Table.from_arrays(
            [before.column(field), after.column(field), *flags, weight],
            names=[*_TRANSITION_COLUMNS, "weight"],
        )
        groups = table.group_by(list(_TRANSITION_COLUMNS), use_threads=False).aggregate([("weight", "sum")])
        for row in groups.to_pylist():
            counters[field][tuple(row[name] for name in _TRANSITION_COLUMNS)] += row["weight_sum"]


def _membership_order(batch: pa.RecordBatch, previous: tuple | None, message: str) -> tuple:
    samples, norms = batch.column("sample"), batch.column("norm")
    if samples.null_count or norms.null_count:
        raise ValueError(message)
    first = (samples[0].as_py(), norms[0].as_py())
    last = (samples[-1].as_py(), norms[-1].as_py())
    left_sample, right_sample = samples.slice(0, len(samples) - 1), samples.slice(1)
    backwards = pc.or_(
        pc.greater(left_sample, right_sample),
        pc.and_(pc.equal(left_sample, right_sample), pc.greater(norms.slice(0, len(norms) - 1), norms.slice(1))),
    )
    if (previous is not None and first < previous) or pc.any(backwards).as_py():
        raise ValueError(message)
    return last


def _membership_changes(before: pa.RecordBatch, after: pa.RecordBatch) -> dict[tuple, Counter]:
    mismatch = pc.or_(
        pc.invert(_equal_with_nulls(before.column("catalogue"), after.column("catalogue"))),
        pc.invert(_equal_with_nulls(before.column("appended"), after.column("appended"))),
    )
    if not pc.any(mismatch).as_py():
        return {}
    first, second = before.filter(mismatch), after.filter(mismatch)
    names = serial.MEMBERSHIP_SCHEMA.names
    tables = [
        pa.Table.from_arrays(
            [batch.column(name) for name in names] + [pa.repeat(pa.scalar(weight, type=pa.int64()), batch.num_rows)],
            names=[*names, "balance"],
        )
        for batch, weight in ((first, 1), (second, -1))
    ]
    groups = pa.concat_tables(tables).group_by(names, use_threads=False).aggregate([("balance", "sum")])
    changes = {}
    for row in groups.to_pylist():
        key = row["sample"], row["norm"]
        changes.setdefault(key, Counter())[(row["catalogue"], row["appended"])] += row["balance_sum"]
    return changes


def _compare_memberships(before: Path, after: Path) -> None:
    """Retain multiset equality even when duplicate membership keys cross batches."""
    message = "Expanded membership population changed"
    previous, pending = None, Counter()
    for first, second in _paired_output_batches(
        before, after, serial.MEMBERSHIP_SCHEMA, serial.MEMBERSHIP_SCHEMA.names, message
    ):
        for name in ("sample", "norm"):
            if not pc.all(_equal_with_nulls(first.column(name), second.column(name))).as_py():
                raise ValueError(message)
        last = _membership_order(first, previous, message)
        changes = _membership_changes(first, second)
        pending.update(changes.pop(previous, Counter()))
        if previous != last:
            if any(pending.values()):
                raise ValueError(message)
            pending.clear()
        for key, balance in changes.items():
            if key == last:
                pending.update(balance)
            elif any(balance.values()):
                raise ValueError(message)
        previous = last
    if any(pending.values()):
        raise ValueError(message)


def _compare(before: dict, after: dict) -> dict:
    """Compare the writers' ordered exports using bounded Arrow batches.

    Owner and peptide keys are verified unique and ordered. Membership keys may
    repeat: signed state counts retain exact multiset equality across batches.
    All writers establish their key order before publishing these artifacts.
    """
    result = {}
    outcomes = [
        "uniref_hit",
        "uhgp90_hit",
        "host_crap_present",
        "search_complete",
        "taxonomy_complete",
        "known_hit_lca",
        "all_hit_lca",
        *_TRANSITION_FIELDS,
    ]
    message = "Expanded output changed original ownership or cohort denominators"
    for population, filename, key, metadata, schema in (
        ("owners", "owner_outcomes.parquet", "owner_id", serial.OWNER_SCHEMA.names[:8], serial.OWNER_SCHEMA),
        ("peptides", "peptide_maps.parquet", "norm", serial.PEPTIDE_SCHEMA.names[:4], serial.PEPTIDE_SCHEMA),
    ):
        summary, transitions, previous = Counter(), {name: Counter() for name in _TRANSITION_FIELDS}, None
        for first, second in _paired_output_batches(
            Path(before["files"][filename]["path"]),
            Path(after["files"][filename]["path"]),
            schema,
            [*metadata, *outcomes],
            message,
        ):
            for name in metadata:
                if not pc.all(_equal_with_nulls(first.column(name), second.column(name))).as_py():
                    raise ValueError(message)
            previous = _population_order(first, key, previous)
            conditions = _comparison_conditions(first, second)
            summary["rows"] += first.num_rows
            for name, condition in conditions.items():
                summary[name] += pc.sum(condition).as_py()
            _add_transitions(first, second, transitions)
        if not summary:
            summary["rows"] = 0
            empty = pa.RecordBatch.from_arrays(
                [pa.array([], type=schema.field(name).type) for name in outcomes], names=outcomes
            )
            for name in _comparison_conditions(empty, empty):
                summary[name] = 0
        values = dict(summary)
        for field, counter in transitions.items():
            values[field + "_transitions"] = [
                dict(zip(_TRANSITION_COLUMNS, key_values, strict=True)) | {"rows": count}
                for key_values, count in sorted(
                    counter.items(), key=lambda item: tuple((v is not None, v) for v in item[0])
                )
            ]
        result[population] = values
    _compare_memberships(
        Path(before["files"]["memberships.parquet"]["path"]), Path(after["files"]["memberships.parquet"]["path"])
    )
    return result


def _stage(work: Path, name: str, execute: Callable[[], dict], progress: queries._Progress) -> dict:  # noqa: C901 -- recursively bind every published stage artifact
    work.mkdir(parents=True, exist_ok=True)
    marker = work / f"{name}.json"

    def encode(value: object) -> object:
        if isinstance(value, Path):
            return {"relation_identity": runner.identity(value)}
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [encode(item) for item in value]
        return value

    def decode(value: object) -> object:
        if isinstance(value, dict):
            if set(value) == {"relation_identity"}:
                return runner.check_identity(value["relation_identity"], digest=True)
            if {"path", "size", "mtime_ns", "sha256"} <= value.keys():
                runner.check_identity(value, digest=True)
                return value
            return {key: decode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item) for item in value]
        return value

    if marker.exists():
        saved = runner.read_json(marker)
        if saved.get("complete") is not True:
            raise ValueError("Incomplete committed reduction stage")
        return decode(saved["result"])
    with progress.blocking(f"expanded reduction {name}"):
        result = execute()
        runner.write_json(marker, {"complete": True, "result": encode(result)})
        return result


def reduce(  # noqa: C901, PLR0912, PLR0915 -- input-bound stage publication
    prepared: Path,
    scan_output: Path,
    output: Path,
    scratch_root: Path,
    threads: int,
    memory_gb: int,
    progress_seconds: float = 60,
) -> dict:
    """Publish complete depth-two/three attribution from bounded typed file stages."""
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
            "file_relations": relations.__file__,
            "scientific_helpers": serial.__file__,
            "taxonomy_summary": serial.taxonomy_io.__file__,
        }.items()
    }
    inputs = _validate(Path(prepared), Path(scan_output), checks, progress)
    output = Path(output).resolve()
    binding = {
        "schema": "expanded_package_reduction_work/v1",
        "preparation": inputs["prepared_identity"],
        "scan": inputs["scan_identity"],
        "producers": producers,
        "output": str(output),
    }
    work_path, completed_path = output / "REDUCTION_WORK.json", output / "REDUCTION.json"
    if completed_path.exists():
        report = runner.read_json(completed_path)
        if report.get("complete") is not True or any(
            report.get(key) != binding[key] for key in ("preparation", "scan", "producers")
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
    if work_path.exists() and runner.read_json(work_path) != binding:
        raise ValueError("Expanded reduction checkpoint input binding changed")
    runner.write_json(work_path, binding)
    work = output / "checkpoint"
    work.mkdir(exist_ok=True)
    started = time.monotonic()
    baseline = _stage(
        work,
        "baseline",
        lambda: _baseline(inputs, checks, work / "baseline_evidence", progress, memory_gb, threads=threads),
        progress,
    )
    group_results = []
    for group, group_scan in inputs["groups"]:
        bound = {**group, "_query_groups": inputs["preparation"]["query_groups"]}
        group_results.append(
            _stage(
                work,
                f"group_{group['group']}",
                lambda bound=bound, group_scan=group_scan: _group(
                    bound,
                    group_scan,
                    inputs,
                    baseline,
                    checks,
                    work / f"group_{bound['group']}",
                    progress,
                    memory_gb,
                    threads=threads,
                ),
                progress,
            )
        )
    generated = preparation_io._sum_counts([group["generated_counts"] for group in group_results])
    if generated != inputs["preparation"]["generated_counts"]:
        raise ValueError("Expanded total generated census mismatch")
    observed = relations.external_sort(
        [Path(group["incomplete"]) for group in group_results],
        work / "observed_incomplete.parquet",
        ("source_id",),
        schema=_COMPLETENESS_SCHEMA,
        memory_bytes=memory_gb * 1024**3 // 3,
    )
    incomplete = iter(relations.scan_rows(observed))
    row = next(incomplete, None)
    for expected in relations.scan_rows(inputs["completeness"]):
        first = 0
        if row is not None and row["source_id"] == expected["source_id"]:
            first = row["first_unsearchable_depth"]
            row = next(incomplete, None)
        if first != expected["first_unsearchable_depth"]:
            raise ValueError("Expanded unsearchable variants disagree with committed completeness metadata")
    if row is not None:
        raise ValueError("Expanded incompleteness outside original bag sources")
    results = {}
    for depth in (0, 2, 3):
        directory = work / "baseline" if depth == 0 else output / f"depth{depth}"
        results[depth] = _stage(
            work,
            f"depth{depth}",
            lambda depth=depth, directory=directory: _write_depth(
                inputs, baseline, group_results, depth, directory, work / f"factor_depth{depth}", memory_gb, progress
            ),
            progress,
        )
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
        "baseline": {key: value for key, value in results[0].items() if key != "files"},
        "fully_resolved_definition": "search_complete AND taxonomy_complete; a rescue additionally requires a new positive UniRef hit",
        "baseline_to_depth2": _compare(results[0], results[2]),
        "baseline_to_depth3": _compare(results[0], results[3]),
        "depth2_to_depth3": _compare(results[2], results[3]),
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
        "baseline_raw_hit_count": baseline["raw_count"],
        "expanded_raw_hit_count": sum(group["raw_hit_count"] for group in group_results),
        "cached_aliases": sum(group["cached_aliases"] for group in group_results),
        "generated_counts": generated,
        "search_complete": all(results[depth]["search_complete"] for depth in (2, 3)),
        "raw_shards_retained": True,
        "comparison": runner.identity(output / "COMPARE.json"),
        "producers": producers,
        "execution": {
            "threads": threads,
            "memory_gb": memory_gb,
            "elapsed_seconds": time.monotonic() - started,
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "topology": topology,
        },
    }
    runner.write_json(completed_path, report)
    return report
