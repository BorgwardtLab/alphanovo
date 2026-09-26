"""Frozen ownership import must preserve sources through read-only SQLite URIs."""

from pathlib import Path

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
    database = Path(preparation["database"]["path"])
    before = identity(database)
    output = tmp_path / "expanded"
    output.mkdir()
    result = expanded._baseline_export(
        output, preparation, scan, serial._Identities(), "request", queries._Progress(60)
    )
    sources = pq.read_table(result["sources"]["path"]).to_pylist()
    bags = {row["original_bag_query_id"]: row["value"] for row in sources if row["kind"] == "bag"}
    assert bags == {101: "A[AA]", 102: "AA[A]", 103: "[DDD]", 104: "[EEE]"}
    exported = {row["query_id"]: row for row in pq.read_table(result["baseline_queries"]["path"]).to_pylist()}
    assert exported[103] == {"query_id": 103, "kind": "bag", "value": "[DDD]", "searchable": 0}
    assert result["population"] == preparation["population"]
    assert identity(database) == before
