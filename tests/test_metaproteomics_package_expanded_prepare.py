"""Frozen ownership import must preserve sources through typed immutable files."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import package_mapping_expanded_prepare as expanded
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from outputs.anchor_mapping_runner import identity, read_json
from tests.test_metaproteomics_package_reduce import _fixture


def test_baseline_export_reads_uri_and_preserves_unsearchable_bag_ownership(tmp_path):
    prepared, scanned = _fixture(tmp_path / "frozen source with spaces")
    preparation = read_json(prepared / "PREPARATION.json")
    scan = read_json(scanned / "SCAN.json")
    database = Path(preparation["files"]["queries.parquet"]["path"])
    before = identity(database)
    output = tmp_path / "expanded"
    output.mkdir()
    result = expanded._baseline_export(
        output, preparation, scan, serial._Identities(), "request", queries._Progress(60), 1
    )
    sources = pq.read_table(result["sources"]["path"]).to_pylist()
    bags = {row["original_bag_query_id"]: row["value"] for row in sources if row["kind"] == "bag"}
    assert bags == {101: "A[AA]", 102: "AA[A]", 103: "[DDD]", 104: "[EEE]"}
    exported = {row["query_id"]: row for row in pq.read_table(result["baseline_queries"]["path"]).to_pylist()}
    assert exported[103] == {"query_id": 103, "kind": "bag", "value": "[DDD]", "searchable": False}
    assert result["population"] == preparation["population"]
    assert identity(database) == before


def test_routing_preserves_aliases_and_reuses_only_searchable_exact_queries(tmp_path):
    prepared, scanned = _fixture(tmp_path / "baseline")
    preparation = read_json(prepared / "PREPARATION.json")
    scan = read_json(scanned / "SCAN.json")
    output = tmp_path / "expanded"
    output.mkdir()
    progress = queries._Progress(60)
    baseline = expanded._baseline_export(output, preparation, scan, serial._Identities(), "request", progress, 1)
    rows = [
        (expanded.rules.encode_query_id(1, 2, 0), "sequence", "AAA", True),
        (expanded.rules.encode_query_id(2, 2, 0), "sequence", "AAA", True),
        (expanded.rules.encode_query_id(3, 2, 0), "sequence", "UNSEEN", True),
        (expanded.rules.encode_query_id(4, 1, 0), "bag", "[DDD]", False),
    ]
    aliases, bags = output / "aliases.parquet", output / "bags.parquet"
    pq.write_table(expanded._table(rows, expanded.QUERY_SCHEMA), aliases)
    pq.write_table(pa.Table.from_batches([], schema=expanded.COMPLETENESS_SCHEMA), bags)
    counts = expanded._counts()
    for query_id, kind, _, searchable in rows:
        expanded._add_count(counts, kind, (query_id >> 30) & 3, bool(searchable))
    part = {"queries": identity(aliases), "bag_completeness": identity(bags), "generated_counts": counts}
    job = {
        "request_sha256": "request",
        "group": 0,
        "parts": [part],
        "baseline_queries": baseline["baseline_queries"],
        "baseline_keys": baseline["baseline_keys"],
        "memory_gb": 1,
    }
    before = identity(preparation["files"]["queries.parquet"]["path"])
    routed = expanded._route_group(output, job, progress)
    cached = pq.read_table(routed["cached"]["path"]).to_pylist()
    delta = pq.read_table(routed["delta"]["path"]).to_pylist()
    assert [row["expanded_query_id"] for row in cached] == [rows[0][0], rows[1][0]]
    assert cached[0]["old_query_id"] == cached[1]["old_query_id"]
    assert [row["query_id"] for row in delta] == [rows[2][0], rows[3][0]]
    assert delta[1]["searchable"] == 0
    assert routed["cached_rows"] == 2
    assert routed["delta_counts"]["unsearchable"] == 1
    assert expanded._route_group(output, job, progress) == routed
    assert identity(preparation["files"]["queries.parquet"]["path"]) == before
