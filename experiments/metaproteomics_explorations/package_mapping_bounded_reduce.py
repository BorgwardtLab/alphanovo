"""Reduce bounded finite-query hits using observation-specific native precursor windows.

Structural candidate evidence is never an assignment. Only a compatible owner
route can project it; acetyl-required routes use a separate, record-verified
protein-terminal channel. All accepted observations survive the final left merge.
"""

# Explicit stage inputs keep coverage, ownership and resource bounds reviewable.
# ruff: noqa: PLR0913

import hashlib
import time
from collections.abc import Iterator
from itertools import groupby, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import package_mapping_bounded_precursor as precursor
from experiments.metaproteomics_explorations import package_mapping_bounded_rules as rules
from experiments.metaproteomics_explorations import package_mapping_expanded as legacy_scan
from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as expanded_prepare
from experiments.metaproteomics_explorations import package_mapping_expanded_reduce as expanded
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations.package_mapping_bounded_rules import MODEL, POLICY
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
_QUERY_SCHEMA = expanded_prepare.QUERY_SCHEMA
_ID_SCHEMA = pa.schema([("query_id", pa.int64())])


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
            ("taxonomy_summary", serial.taxonomy_io),
            ("file_reduction", concurrent),
            ("file_relations", relations),
            ("native_mass_and_taxonomy", runner),
        )
    } | {"bounded_reducer": runner.identity(__file__)}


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
    if scan.get("references") != base["references"] or preparation.get("source_files") != base["files"]:
        raise ValueError("Bounded references or baseline ownership files changed")
    query_path = checks.check(base["files"]["queries.parquet"], digest=True)
    if (
        preparation.get("original_query_coverage") != base_scan["query_coverage"]
        or scanner.query_coverage(query_path) != base_scan["query_coverage"]
    ):
        raise ValueError("Baseline queries do not match candidate query coverage")
    serial._validate_prepared_files(base, checks)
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
        checks.check(group["queries"], digest=True)
        checks.check(group["cached"], digest=True)
        group_scan = runner.read_json(checks.check(scanned[index]["scan"], digest=True))
        if (
            group_scan.get("complete") is not True
            or group_scan.get("group") != index
            or group_scan.get("kind") != group["kind"]
            or group_scan.get("queries") != group["query_coverage"]["counts"]
            or group_scan.get("query_coverage") != group["query_coverage"]
            or group_scan.get("preparation") != prepared_identity
            or group_scan.get("policy") != POLICY
            or group_scan.get("scientific_model") != MODEL
        ):
            raise ValueError(f"Incompatible bounded group scan {index}")
        expanded._producers(group_scan, checks)
        work = runner.read_json(checks.check(scanned[index]["work"], digest=True))
        if work.get("queries") != group["queries"]:
            raise ValueError("Bounded scan changed its frozen query file")
        digest = hashlib.sha256(runner.compact(work).encode()).hexdigest()
        if group_scan.get("work_sha256") != digest or any(
            group_scan.get(key) != value for key, value in work.items() if key not in {"schema", "queries"}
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
            if (
                shard.get("query_filter") is not None
                or shard["query_visits"] != shard["chunks"] * group["query_coverage"]["counts"]["searchable"]
            ):
                raise ValueError("Bounded partition did not consume every delta query")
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
        "files": base["files"],
        "groups": pairs,
    }


_GROUP_WINDOW_SCHEMA = pa.schema(
    [
        ("group_id", pa.int64()),
        ("norm", pa.string()),
        ("form_id", pa.int64()),
        ("bag_query_id", pa.int64()),
        *list(precursor.OWNER_WINDOW_SCHEMA)[1:],
    ]
)
_ROUTE_SCHEMA = pa.schema([("query_id", pa.int64()), ("group_id", pa.int64()), ("route", pa.int32())])
_GROUP_EVIDENCE_SCHEMA = pa.schema([("group_id", pa.int64()), ("reference", pa.string()), ("taxid", pa.int64())])


def _initialize(inputs: dict, windows: Path, work: Path, memory_gb: int) -> dict:  # noqa: C901 -- exact population, window and completeness validation
    work.mkdir(parents=True, exist_ok=True)
    budget = memory_gb * 1024**3 // 3
    expected = expanded_prepare._source_rows(inputs["base"], work, memory_gb)
    observed = (
        tuple(row[name] for name in expanded_prepare.SOURCE_SCHEMA.names)
        for row in relations.scan_rows(Path(inputs["preparation"]["sources"]["path"]))
    )
    if any(left != right for left, right in zip_longest(expected, observed)):
        raise ValueError("Bounded sources differ from the deterministic complete baseline population")
    owner_path = Path(inputs["files"]["owners.parquet"]["path"])
    names = ("owner_id", "norm", "form_id", "bag_query_id")
    owner_schema = pa.schema([pq.read_schema(owner_path).field(name) for name in names])
    owners = relations.Relation((owner_path,), owner_schema, ("owner_id",), inputs["base"]["population"]["owners"])
    window_relation = expanded._relation(windows, ("owner_id",))
    joined_schema = pa.schema([*owner_schema, *list(precursor.OWNER_WINDOW_SCHEMA)[1:]])
    joined = relations.merge_join(
        owners, window_relation, ("owner_id",), ("owner_id",), joined_schema, how="outer", memory_bytes=budget
    )

    def checked() -> Iterator[pa.RecordBatch]:
        for batch in joined:
            if (
                batch.column("owner_id").null_count
                or batch.column("norm").null_count
                or any(
                    batch.column(f"{bound}{index}").null_count
                    or pc.any(pc.greater(batch.column(f"lower{index}"), batch.column(f"upper{index}"))).as_py()
                    for index in range(4)
                    for bound in ("lower", "upper")
                )
            ):
                raise ValueError("Native windows do not cover exactly the accepted owners or are invalid")
            yield batch

    addressed = relations.sort_relation(
        checked(), joined_schema, ("owner_id",), work / "addressed.parquet", memory_bytes=budget
    )
    if addressed.rows != inputs["base"]["population"]["owners"]:
        raise ValueError("Native windows do not cover exactly the accepted owners")
    signature = tuple(joined_schema.names[1:])
    groups = relations.sort_relation(
        (batch.select(list(signature)) for batch in relations.scan_batches(addressed)),
        pa.schema(list(joined_schema)[1:]),
        signature,
        work / "signatures.parquet",
        memory_bytes=budget,
        unique=True,
    )

    def numbered() -> Iterator[pa.RecordBatch]:
        offset = 1
        for batch in relations.scan_batches(groups):
            yield pa.RecordBatch.from_arrays(
                [pa.array(np.arange(offset, offset + batch.num_rows, dtype=np.int64)), *batch.columns],
                schema=_GROUP_WINDOW_SCHEMA,
            )
            offset += batch.num_rows

    group_path = work / "groups.parquet"
    relations.write_batches(group_path, _GROUP_WINDOW_SCHEMA, numbered())
    by_signature = expanded._sorted(group_path, work / "groups_by_signature.parquet", signature, memory_gb)
    owner_signatures = expanded._sorted(addressed.paths[0], work / "owners_by_signature.parquet", signature, memory_gb)
    map_schema = pa.schema([("owner_id", pa.int64()), ("group_id", pa.int64())])
    mapped = relations.merge_join(
        owner_signatures, by_signature, signature, signature, map_schema, memory_bytes=budget, nulls_equal=True
    )
    owner_groups = work / "owner_groups.parquet"
    relations.sort_relation(mapped, map_schema, ("group_id", "owner_id"), owner_groups, memory_bytes=budget)
    sequence_count = inputs["preparation"]["source_counts"]["sequence"]
    source_count = inputs["preparation"]["source_counts"]["total"]
    expected_bag = sequence_count + 1
    for row in relations.scan_rows(Path(inputs["preparation"]["bag_completeness"]["path"])):
        if (
            row["source_id"] != expected_bag
            or row["first_unsearchable_depth"] is None
            or not 0 <= row["first_unsearchable_depth"] <= 2
        ):
            raise ValueError("Bounded bag completeness does not cover exactly the original bags")
        expected_bag += 1
    if expected_bag != source_count + 1:
        raise ValueError("Bounded bag completeness does not cover exactly the original bags")
    expanded_inputs = {
        **inputs,
        "sources": Path(inputs["preparation"]["sources"]["path"]),
        "completeness": Path(inputs["preparation"]["bag_completeness"]["path"]),
    }
    completeness = expanded._owner_completeness(expanded_inputs, work, 2, memory_gb)
    return {
        "groups": group_path,
        "owner_groups": owner_groups,
        "owner_completeness": completeness,
        "owners": addressed.rows,
        "norms": inputs["base"]["population"]["norms"],
    }


def _candidate_evidence(  # noqa: C901 -- validate every raw partition before projection
    scan: dict,
    group: dict | None,
    preparation: dict,
    checks: serial._Identities,
    progress: queries._Progress,
    work: Path,
    memory_gb: int,
) -> dict:
    raw_count = 0

    def batches() -> Iterator[pa.RecordBatch]:
        nonlocal raw_count
        for shard in scan["shards"]:
            path = checks.check(shard["output"], digest=True)
            reference = shard["reference"]
            if reference not in serial.REFERENCES:
                raise ValueError("Unexpected candidate reference")
            filtered = shard.get("query_filter") is not None
            if filtered and (group is None or group["kind"] != "sequence"):
                raise ValueError("Legacy query filtering is only valid for sequence groups")
            with pq.ParquetFile(path) as parquet:
                if (
                    not parquet.schema_arrow.equals(scanner.HIT_SCHEMA, check_metadata=False)
                    or parquet.metadata.num_rows != shard["hit_count"]
                ):
                    raise ValueError(f"Raw candidate schema/count changed: {path}")
                for batch in parquet.iter_batches(batch_size=serial.BATCH_SIZE, use_threads=False):
                    ids = batch.column("query_id")
                    if (
                        ids.null_count
                        or pc.any(pc.less_equal(ids, 0)).as_py()
                        or any(
                            batch.column(name).null_count or pc.any(pc.equal(batch.column(name), "")).as_py()
                            for name in ("protein_id", "record_id", "header")
                        )
                    ):
                        raise ValueError("Missing candidate query/protein provenance")
                    taxids = batch.column("taxid")
                    if reference == "uniref100" and (taxids.null_count or pc.any(pc.less_equal(taxids, 0)).as_py()):
                        raise ValueError("Invalid raw UniRef TaxID")
                    selected = batch
                    if filtered:
                        values = ids.to_numpy(zero_copy_only=False)
                        sources = values >> 32
                        selected = batch.filter(
                            pa.array(
                                (((values >> 30) & 3) == 2)
                                & (sources >= 1)
                                & (sources <= preparation["source_counts"]["sequence"])
                                & (((sources - 1) % preparation["sequence_groups"]) == group["group"])
                            )
                        )
                    table = pa.Table.from_arrays(
                        [
                            selected.column("query_id"),
                            pa.repeat(reference, selected.num_rows),
                            selected.column("taxid")
                            if reference == "uniref100"
                            else pa.nulls(selected.num_rows, pa.int64()),
                        ],
                        schema=precursor.TERMINAL_EVIDENCE_SCHEMA,
                    )
                    if table.num_rows:
                        compact = table.group_by(table.schema.names).aggregate([])
                        yield from compact.to_batches()
            raw_count += shard["hit_count"]
            progress.emit("Factored {:,} raw candidate rows", raw_count)

    work.mkdir(parents=True, exist_ok=True)
    evidence = work / "evidence.parquet"
    result = relations.sort_relation(
        batches(),
        precursor.TERMINAL_EVIDENCE_SCHEMA,
        tuple(precursor.TERMINAL_EVIDENCE_SCHEMA.names),
        evidence,
        memory_bytes=memory_gb * 1024**3 // 3,
        unique=True,
    )
    return {"evidence": evidence, "raw_hit_count": raw_count, "distinct_candidate_evidence": result.rows}


def _matched_catalog(
    inputs: dict, group: dict | None, fresh: Path, baseline: dict | None, work: Path, memory_gb: int
) -> dict:
    budget = memory_gb * 1024**3 // 3
    key_path = work / "positive_ids.parquet"
    ids = relations.external_sort(fresh, key_path, ("query_id",), schema=_ID_SCHEMA, memory_bytes=budget, unique=True)
    query_path = Path(inputs["files"]["queries.parquet"]["path"] if group is None else group["queries"]["path"])
    query_relation = expanded._relation(query_path, ("query_id",))
    joined = relations.merge_join(
        ids,
        query_relation,
        ("query_id",),
        ("query_id",),
        expanded_prepare.QUERY_SCHEMA,
        how="left",
        memory_bytes=budget,
    )

    def checked() -> Iterator[pa.RecordBatch]:
        for batch in joined:
            if (
                batch.column("kind").null_count
                or pc.any(pc.invert(pc.fill_null(batch.column("searchable"), fill_value=False))).as_py()
            ):
                raise ValueError("Unknown or unsearchable matched query ID")
            yield batch

    matched = work / "fresh_queries.parquet"
    relations.write_batches(matched, expanded_prepare.QUERY_SCHEMA, checked())
    if group is None:
        return {"matched_queries": matched, "evidence": fresh, "cached_hit_aliases": 0}
    cached = expanded._sorted(
        Path(group["cached"]["path"]), work / "cached_by_old.parquet", ("old_query_id",), memory_gb
    )
    base_evidence = expanded._relation(Path(baseline["evidence"]), ("query_id",))
    joined_schema = pa.schema([*expanded._CACHED_SCHEMA, ("reference", pa.string()), ("taxid", pa.int64())])
    joined = relations.merge_join(
        cached, base_evidence, ("old_query_id",), ("query_id",), joined_schema, memory_bytes=budget
    )
    schema = pa.schema([("query_id", pa.int64()), ("reference", pa.string()), ("taxid", pa.int64())])
    cached_evidence = work / "cached_evidence.parquet"
    relations.write_batches(
        cached_evidence,
        schema,
        (
            pa.RecordBatch.from_arrays(
                [batch.column("expanded_query_id"), batch.column("reference"), batch.column("taxid")], schema=schema
            )
            for batch in joined
        ),
    )
    cached_ids = relations.external_sort(
        cached_evidence, work / "cached_ids.parquet", ("query_id",), schema=_ID_SCHEMA, memory_bytes=budget, unique=True
    )
    expanded_inputs = {"base": inputs["base"]}
    cache_catalog = expanded._cached_queries(group, expanded_inputs, work, memory_gb)
    catalog = expanded._sorted(cache_catalog, work / "cache_catalog.parquet", ("query_id",), memory_gb)
    stream = relations.merge_join(
        cached_ids, catalog, ("query_id",), ("query_id",), expanded_prepare.QUERY_SCHEMA, memory_bytes=budget
    )
    cached_values = work / "cached_values.parquet"
    cached_count = relations.write_batches(cached_values, expanded_prepare.QUERY_SCHEMA, stream)
    evidence = work / "all_evidence.parquet"
    relations.external_sort(
        [fresh, cached_evidence], evidence, tuple(schema.names), schema=schema, memory_bytes=budget, unique=True
    )
    output = work / "matched_queries.parquet"
    relation = relations.external_sort(
        [matched, cached_values], output, ("query_id",), schema=expanded_prepare.QUERY_SCHEMA, memory_bytes=budget
    )
    previous = 0
    preparation = inputs["preparation"]
    for batch in relations.scan_batches(relation):
        ids = batch.column("query_id").to_numpy(zero_copy_only=False)
        source = ids >> 32
        depth = (ids >> 30) & 3
        expected_group = (
            (source - 1) % preparation["sequence_groups"]
            if group["kind"] == "sequence"
            else preparation["sequence_groups"]
            + (source - preparation["source_counts"]["sequence"] - 1) % preparation["bag_groups"]
        )
        if len(ids) and (ids[0] <= previous or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("Cached/fresh alias coverage overlaps")
        if (
            np.any(source < 1)
            or np.any(source > preparation["source_counts"]["total"])
            or np.any(expected_group != group["group"])
            or np.any(depth < 1)
            or np.any(depth > 2)
            or (group["kind"] == "sequence" and np.any(depth != 2))
            or pc.any(pc.not_equal(batch.column("kind"), group["kind"])).as_py()
        ):
            raise ValueError("Matched bounded alias has invalid generating source, group or depth")
        if len(ids):
            previous = ids[-1]
    return {"matched_queries": output, "evidence": evidence, "cached_hit_aliases": cached_count}


def _eligible_groups(
    inputs: dict, population: dict, matched: Path, group: dict | None, work: Path, memory_gb: int
) -> Path:
    budget = memory_gb * 1024**3 // 3
    groups_path = Path(population["groups"])
    projected = pa.schema(
        [("query_id", pa.int64()), ("group_id", pa.int64()), *list(precursor.OWNER_WINDOW_SCHEMA)[1:]]
    )
    query_ids = relations.external_sort(
        matched, work / "eligible_ids.parquet", ("query_id",), schema=_ID_SCHEMA, memory_bytes=budget
    )
    parts = []
    routes = (("norm_queries.parquet", "norm"), ("form_queries.parquet", "form_id")) if group is None else ()
    for table_name, key in routes:
        path = Path(inputs["files"][table_name]["path"])
        table = expanded._sorted(path, work / f"{key}_queries.parquet", ("query_id",), memory_gb)
        schema = pa.schema([("query_id", pa.int64()), table.schema.field(key)])
        links = relations.merge_join(query_ids, table, ("query_id",), ("query_id",), schema, memory_bytes=budget)
        linked = relations.sort_relation(
            links, schema, (key, "query_id"), work / f"positive_{key}.parquet", memory_bytes=budget, unique=True
        )
        targets = expanded._sorted(groups_path, work / f"groups_by_{key}.parquet", (key,), memory_gb)
        stream = relations.merge_join(linked, targets, (key,), (key,), projected, memory_bytes=budget)
        output = work / f"eligible_{key}.parquet"
        relations.write_batches(output, projected, stream)
        parts.append(output)
    targets = expanded._sorted(groups_path, work / "groups_by_bag.parquet", ("bag_query_id",), memory_gb)
    if group is None:
        stream = relations.merge_join(
            query_ids, targets, ("query_id",), ("bag_query_id",), projected, memory_bytes=budget
        )
        output = work / "eligible_bag.parquet"
        relations.write_batches(output, projected, stream)
        parts.append(output)
    else:
        schema = pa.schema([("query_id", pa.int64()), ("source_id", pa.int64())])

        def encoded() -> Iterator[pa.RecordBatch]:
            for batch in relations.scan_batches(query_ids):
                ids = batch.column("query_id").to_numpy(zero_copy_only=False)
                yield pa.RecordBatch.from_arrays([batch.column("query_id"), pa.array(ids >> 32)], schema=schema)

        encoded_ids = relations.sort_relation(
            encoded(), schema, ("source_id",), work / "encoded_ids.parquet", memory_bytes=budget
        )
        sources = expanded._relation(Path(inputs["preparation"]["sources"]["path"]), ("source_id",))
        schema = pa.schema([("query_id", pa.int64()), *expanded._SOURCE_SCHEMA])
        source_links = relations.merge_join(
            encoded_ids, sources, ("source_id",), ("source_id",), schema, memory_bytes=budget
        )
        key = "norm" if group["kind"] == "sequence" else "bag_query_id"
        linked_schema = pa.schema([("query_id", pa.int64()), (key, pa.string() if key == "norm" else pa.int64())])
        linked_batches = (
            pa.RecordBatch.from_arrays(
                [batch.column("query_id"), batch.column("value" if key == "norm" else "original_bag_query_id")],
                schema=linked_schema,
            )
            for batch in source_links
        )
        links = relations.sort_relation(
            linked_batches, linked_schema, (key,), work / "source_links.parquet", memory_bytes=budget
        )
        target = expanded._sorted(groups_path, work / "source_groups.parquet", (key,), memory_gb)
        stream = relations.merge_join(links, target, (key,), (key,), projected, memory_bytes=budget)
        output = work / "eligible_source.parquet"
        relations.write_batches(output, projected, stream)
        parts.append(output)
    output = work / "eligible_groups.parquet"
    relations.external_sort(parts, output, ("query_id", "group_id"), schema=projected, memory_bytes=budget, unique=True)
    return output


def _mass_routes(
    inputs: dict,
    population: dict,
    catalog: dict,
    group: dict | None,
    work: Path,
    memory_gb: int,
    progress: queries._Progress,
) -> dict:
    eligible = _eligible_groups(inputs, population, Path(catalog["matched_queries"]), group, work, memory_gb)
    stream = iter(groupby(relations.scan_rows(eligible), key=lambda row: row["query_id"]))
    current = next(stream, None)
    profile = runner.mass_profile()
    count = eligible_count = unrestricted = acetyl = 0

    def routes() -> Iterator[dict]:
        nonlocal current, count, eligible_count, unrestricted, acetyl
        for query_id, kind, value, _ in scanner.query_rows(Path(catalog["matched_queries"])):
            options = precursor.query_mass_options(kind, value, profile)
            count += 1
            if current is not None and current[0] == query_id:
                for owner_group in current[1]:
                    eligible_count += 1
                    windows = tuple((owner_group[f"lower{index}"], owner_group[f"upper{index}"]) for index in range(4))
                    route = precursor.owner_route(options, windows)
                    if route:
                        unrestricted += route == 1
                        acetyl += route == 2
                        yield {"query_id": query_id, "group_id": owner_group["group_id"], "route": route}
                current = next(stream, None)
            progress.emit("Computed native mass routes for {:,} matched queries", count)
        if current is not None:
            raise ValueError("Eligible route has no positive query")

    route_path = work / "routes.parquet"
    relations.write_rows(route_path, _ROUTE_SCHEMA, routes())
    terminal_schema = pa.schema([("query_id", pa.int64()), ("group_id", pa.int64())])
    terminal = work / "terminal_routes.parquet"
    relation = expanded._relation(route_path, ("query_id",))
    accepted_schema = pa.schema([("query_id", pa.int64()), ("group_id", pa.int64())])
    accepted = work / "unrestricted_routes.parquet"

    def selected(which: int) -> Iterator[pa.RecordBatch]:
        for batch in relations.scan_batches(relation):
            yield batch.filter(pc.equal(batch.column("route"), which)).select(accepted_schema.names)

    relations.write_batches(accepted, accepted_schema, selected(1))
    relations.write_batches(terminal, terminal_schema, selected(2))
    output = work / "accepted.parquet"
    joined = relations.merge_join(
        expanded._relation(accepted, ("query_id",)),
        expanded._relation(Path(catalog["evidence"]), ("query_id",)),
        ("query_id",),
        ("query_id",),
        _GROUP_EVIDENCE_SCHEMA,
        memory_bytes=memory_gb * 1024**3 // 3,
    )
    relations.sort_relation(
        joined,
        _GROUP_EVIDENCE_SCHEMA,
        tuple(_GROUP_EVIDENCE_SCHEMA.names),
        output,
        memory_bytes=memory_gb * 1024**3 // 3,
        unique=True,
    )
    return {
        "accepted": output,
        "terminal_routes": terminal,
        "matched_queries": count,
        "eligible_owner_query_pairs": eligible_count,
        "unrestricted_owner_routes": unrestricted,
        "acetyl_required_owner_routes": acetyl,
    }


def _spool_terminal(spool_queries: Path, scan: dict, destination: Path, memory_gb: int = 1) -> dict:
    """Pack complete matching witness records into one typed file per stage."""
    if pq.ParquetFile(spool_queries).metadata.num_rows == 0:
        return {"rows": 0, "files": []}
    destination.mkdir(parents=True, exist_ok=True)
    budget = memory_gb * 1024**3 // 3
    with TemporaryDirectory(prefix="bounded-terminal-stage-") as scratch:
        work = Path(scratch)
        lookup = relations.build_lookup(spool_queries, "raw_query_id", work / "lookup")
        keys = np.load(lookup["keys"], mmap_mode="r")
        raw_schema = pa.schema(
            [
                ("raw_query_id", pa.int64()),
                ("reference", pa.string()),
                ("partition", pa.int32()),
                ("partitions", pa.int32()),
                *list(scanner.HIT_SCHEMA)[1:],
            ]
        )

        def candidates() -> Iterator[pa.RecordBatch]:
            for shard in scan["shards"]:
                for batch in relations.scan_batches(Path(shard["output"]["path"])):
                    ids = batch.column("query_id").to_numpy(zero_copy_only=False)
                    positions = np.searchsorted(keys, ids)
                    keep = positions < len(keys)
                    if len(keys):
                        keep &= keys[np.minimum(positions, len(keys) - 1)] == ids
                    selected = batch.filter(pa.array(keep))
                    yield pa.RecordBatch.from_arrays(
                        [
                            selected.column("query_id"),
                            pa.repeat(shard["reference"], selected.num_rows),
                            pa.repeat(pa.scalar(shard["partition"], pa.int32()), selected.num_rows),
                            pa.repeat(
                                pa.scalar(scan["partition_counts"][shard["reference"]], pa.int32()), selected.num_rows
                            ),
                            *selected.columns[1:],
                        ],
                        schema=raw_schema,
                    )

        raw = relations.sort_relation(
            candidates(), raw_schema, ("raw_query_id",), work / "hits.parquet", memory_bytes=budget
        )
        query_relation = expanded._relation(spool_queries, ("raw_query_id",))
        joined = relations.merge_join(
            raw,
            query_relation,
            ("raw_query_id",),
            ("raw_query_id",),
            precursor.TERMINAL_CANDIDATE_SCHEMA,
            memory_bytes=budget,
        )
        private = work / "candidates.parquet"
        result = relations.sort_relation(
            joined,
            precursor.TERMINAL_CANDIDATE_SCHEMA,
            tuple(precursor.TERMINAL_CANDIDATE_SCHEMA.names),
            private,
            memory_bytes=budget,
            unique=True,
        )
        files = []
        if result.rows:
            path = destination / "candidates.parquet"
            relations._publish(private, path)
            files.append(runner.identity(path))
    return {"rows": result.rows, "files": files}


def _candidate_stage(
    inputs: dict,
    population: dict,
    group: dict | None,
    scan: dict,
    baseline: dict | None,
    checks: serial._Identities,
    progress: queries._Progress,
    work: Path,
    candidate_output: Path,
    memory_gb: int,
) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    evidence = _candidate_evidence(scan, group, inputs["preparation"], checks, progress, work, memory_gb)
    catalog = _matched_catalog(inputs, group, Path(evidence["evidence"]), baseline, work, memory_gb)
    routes = _mass_routes(inputs, population, catalog, group, work, memory_gb, progress)
    terminal_ids = relations.external_sort(
        Path(routes["terminal_routes"]),
        work / "terminal_ids.parquet",
        ("query_id",),
        schema=_ID_SCHEMA,
        memory_bytes=memory_gb * 1024**3 // 3,
        unique=True,
    )
    query_schema = expanded_prepare.QUERY_SCHEMA
    stream = relations.merge_join(
        terminal_ids,
        expanded._relation(Path(catalog["matched_queries"]), ("query_id",)),
        ("query_id",),
        ("query_id",),
        query_schema,
        memory_bytes=memory_gb * 1024**3 // 3,
    )
    selected = work / "terminal_queries.parquet"
    relations.write_batches(selected, query_schema, stream)
    spool_schema = pa.schema([("raw_query_id", pa.int64()), *list(query_schema)[:-1]])
    spool_paths = []
    fresh = work / "fresh_spool.parquet"
    query_path = Path(group["queries"]["path"] if group is not None else inputs["files"]["queries.parquet"]["path"])
    fresh_ids = relations.Relation(
        (query_path,), _ID_SCHEMA, ("query_id",), pq.ParquetFile(query_path).metadata.num_rows
    )
    fresh_stream = relations.merge_join(
        expanded._relation(selected, ("query_id",)),
        fresh_ids,
        ("query_id",),
        ("query_id",),
        query_schema,
        how="left_semi",
        memory_bytes=memory_gb * 1024**3 // 3,
    )
    relations.write_batches(
        fresh,
        spool_schema,
        (
            pa.RecordBatch.from_arrays(
                [batch.column("query_id"), batch.column("query_id"), batch.column("kind"), batch.column("value")],
                schema=spool_schema,
            )
            for batch in fresh_stream
        ),
    )
    fresh_sorted = expanded._sorted(fresh, work / "fresh_spool_sorted.parquet", ("raw_query_id",), memory_gb)
    fresh_report = _spool_terminal(fresh_sorted.paths[0], scan, candidate_output / "fresh", memory_gb)
    spool_paths.extend(fresh_report["files"])
    if group is not None:
        cached = expanded._sorted(
            Path(group["cached"]["path"]), work / "cached_by_expanded.parquet", ("expanded_query_id",), memory_gb
        )
        cached_schema = pa.schema([*query_schema, ("old_query_id", pa.int64())])
        cached_stream = relations.merge_join(
            expanded._relation(selected, ("query_id",)),
            cached,
            ("query_id",),
            ("expanded_query_id",),
            cached_schema,
            memory_bytes=memory_gb * 1024**3 // 3,
        )
        path = work / "cached_spool.parquet"
        relations.write_batches(
            path,
            spool_schema,
            (
                pa.RecordBatch.from_arrays(
                    [
                        batch.column("old_query_id"),
                        batch.column("query_id"),
                        batch.column("kind"),
                        batch.column("value"),
                    ],
                    schema=spool_schema,
                )
                for batch in cached_stream
            ),
        )
        sorted_cached = expanded._sorted(path, work / "cached_spool_sorted.parquet", ("raw_query_id",), memory_gb)
        cached_report = _spool_terminal(
            sorted_cached.paths[0], inputs["base_scan"], candidate_output / "cached", memory_gb
        )
        spool_paths.extend(cached_report["files"])
    return {
        **evidence,
        **catalog,
        **routes,
        "terminal_candidate_files": spool_paths,
        "terminal_candidate_rows": sum(pq.ParquetFile(record["path"]).metadata.num_rows for record in spool_paths),
    }


def _project_terminal(stages: list[dict], terminal: Path, work: Path, memory_gb: int) -> Path:
    route_schema = pa.schema([("query_id", pa.int64()), ("group_id", pa.int64())])
    routes = relations.external_sort(
        [Path(stage["terminal_routes"]) for stage in stages],
        work / "all_terminal_routes.parquet",
        ("query_id", "group_id"),
        schema=route_schema,
        memory_bytes=memory_gb * 1024**3 // 3,
        unique=True,
    )
    stream = relations.merge_join(
        routes,
        expanded._relation(terminal, ("query_id",)),
        ("query_id",),
        ("query_id",),
        _GROUP_EVIDENCE_SCHEMA,
        memory_bytes=memory_gb * 1024**3 // 3,
    )
    path = work / "terminal_accepted.parquet"
    relations.sort_relation(
        stream,
        _GROUP_EVIDENCE_SCHEMA,
        tuple(_GROUP_EVIDENCE_SCHEMA.names),
        path,
        memory_bytes=memory_gb * 1024**3 // 3,
        unique=True,
    )
    return path


def _factor_outputs(
    inputs: dict,
    population: dict,
    stages: list[dict],
    terminal: Path,
    work: Path,
    memory_gb: int,
    progress: queries._Progress,
) -> dict:
    budget = memory_gb * 1024**3 // 3
    group_evidence = relations.external_sort(
        [Path(stage["accepted"]) for stage in stages] + [terminal],
        work / "group_evidence.parquet",
        tuple(_GROUP_EVIDENCE_SCHEMA.names),
        schema=_GROUP_EVIDENCE_SCHEMA,
        memory_bytes=budget,
        unique=True,
    )
    owner_groups = expanded._relation(Path(population["owner_groups"]), ("group_id",))
    schema = pa.schema([("owner_id", pa.int64()), ("reference", pa.string()), ("taxid", pa.int64())])
    stream = relations.merge_join(
        owner_groups, group_evidence, ("group_id",), ("group_id",), schema, memory_bytes=budget
    )
    evidence = work / "owner_evidence.parquet"
    relations.write_batches(evidence, schema, stream)
    result = {}
    for suffix, value, reference in (("taxa", "taxid", "uniref100"), ("presence", "reference", None)):
        target = pa.schema([("owner_id", pa.int64()), schema.field(value)])

        def selected() -> Iterator[pa.RecordBatch]:
            for batch in relations.scan_batches(evidence):
                mask = (
                    pc.equal(batch.column("reference"), reference)
                    if reference
                    else pc.not_equal(batch.column("reference"), "uniref100")
                )
                yield batch.filter(mask).select(target.names)

        output = work / f"owner_{suffix}.parquet"
        relations.sort_relation(selected(), target, tuple(target.names), output, memory_bytes=budget, unique=True)
        result[f"owner_{suffix}"] = output
    empty_evidence = {}
    for suffix, value, datatype in (("taxa", "taxid", pa.int64()), ("presence", "reference", pa.string())):
        path = work / f"query_{suffix}.parquet"
        relations.write_rows(path, pa.schema([("query_id", pa.int64()), (value, datatype)]), [])
        empty_evidence[f"query_{suffix}"] = path
    factored = concurrent._factor(
        inputs["base"],
        empty_evidence,
        work / "factor",
        memory_gb,
        progress,
        owner_completeness=Path(population["owner_completeness"]),
    )
    return {"factored": factored, "owner_evidence": result}


def _write_outputs(inputs: dict, factored: dict, output: Path, progress: queries._Progress) -> dict:
    result = concurrent._write_outputs(
        inputs["base"], factored["factored"], output, progress, owner_evidence=factored["owner_evidence"]
    )
    result["files"] = {name: runner.identity(output / name) for name in concurrent.OUTPUT_NAMES}
    result["outputs"] = {
        name: {
            "rows": pq.ParquetFile(record["path"]).metadata.num_rows,
            "summary": result["owner_summary"]
            if name == "owner_outcomes.parquet"
            else result["peptide_summary"]
            if name == "peptide_maps.parquet"
            else {},
        }
        for name, record in result["files"].items()
    }
    result["search_complete"] = result["peptide_summary"].get("search_complete:false", 0) == 0
    return result


def reduce(  # noqa: C901 -- input-bound stage publication
    prepared: Path, scan_output: Path, output: Path, workers: int, memory_gb: int, progress_seconds: float = 60
) -> dict:
    """Publish native precursor-aware all-hit mappings from bounded file stages."""
    progress = queries._Progress(progress_seconds)
    topology = scanner._topology(workers)
    if memory_gb < 1:
        raise ValueError("memory_gb must be positive")
    checks = serial._Identities()
    inputs = _validate(Path(prepared), Path(scan_output), checks)
    output = Path(output).resolve()
    producers = _producers()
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
        if report.get("complete") is not True or any(
            report.get(key) != binding[key]
            for key in ("preparation", "scan", "producers", "scientific_model", "policy")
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
    if work_path.exists() and runner.read_json(work_path) != binding:
        raise ValueError("Bounded reduction checkpoint inputs changed")
    runner.write_json(work_path, binding)
    work = output / "checkpoint"
    candidates = work / "terminal_candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    empty = candidates / "empty.parquet"
    if not empty.exists():
        relations.write_rows(empty, precursor.TERMINAL_CANDIDATE_SCHEMA, [])
    started = time.monotonic()
    windows = precursor.load_owner_windows(inputs["base"], work / "owner_windows", memory_gb)
    population = expanded._stage(
        work, "population", lambda: _initialize(inputs, windows, work / "population", memory_gb), progress
    )
    stages = {}
    baseline = expanded._stage(
        work,
        "baseline",
        lambda: _candidate_stage(
            inputs,
            population,
            None,
            inputs["base_scan"],
            None,
            checks,
            progress,
            work / "baseline",
            candidates / "baseline",
            memory_gb,
        ),
        progress,
    )
    stages["baseline"] = baseline
    for group, scan in inputs["groups"]:
        name = f"group_{group['group']:04d}"
        stages[name] = expanded._stage(
            work,
            name,
            lambda group=group, scan=scan, name=name: _candidate_stage(
                inputs, population, group, scan, baseline, checks, progress, work / name, candidates / name, memory_gb
            ),
            progress,
        )
    terminal = precursor.terminal_evidence(
        candidates, inputs["base"], work / "terminal", workers, memory_gb, progress_seconds
    )
    accepted = expanded._stage(
        work,
        "terminal",
        lambda: {"accepted": _project_terminal(list(stages.values()), terminal, work, memory_gb)},
        progress,
    )
    factored = expanded._stage(
        work,
        "factor_outputs",
        lambda: _factor_outputs(
            inputs, population, list(stages.values()), accepted["accepted"], work, memory_gb, progress
        ),
        progress,
    )
    published = expanded._stage(work, "outputs", lambda: _write_outputs(inputs, factored, output, progress), progress)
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
        "source_files": inputs["files"],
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
        "stages": {
            name: {key: value for key, value in stage.items() if not isinstance(value, Path)}
            for name, stage in stages.items()
        },
        "search_complete": published["search_complete"],
        "elapsed_seconds": time.monotonic() - started,
        **published,
    }
    runner.write_json(completed, report)
    return report


@app.command("reduce")
def main(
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
