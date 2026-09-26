"""All-hit and resumable-coverage contracts for inherited shared query indices."""

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_scan as reference_scan
from experiments.metaproteomics_explorations import package_mapping_shared as shared_scan
from outputs import anchor_mapping_runner as runner
from tests.test_metaproteomics_package_scan import (
    active_parent_thread as active_parent_thread,  # noqa: PLC0414 -- pytest fixture re-export
)
from tests.test_metaproteomics_package_scan import prepared as prepared  # noqa: PLC0414 -- pytest fixture re-export


def _hits(manifest: dict) -> Counter:
    return Counter(
        (shard["reference"], row["query_id"], row["record_id"], row["protein_id"], row["header"], row["taxid"])
        for shard in manifest["shards"]
        for row in pq.read_table(shard["output"]["path"]).to_pylist()
    )


@pytest.mark.usefixtures("active_parent_thread")
def test_shared_indices_preserve_all_hits_with_an_active_parent_thread(prepared: Path, tmp_path: Path) -> None:
    options = {"partitions": 11, "chunk_residues": 8}
    expected = reference_scan.scan(prepared, tmp_path / "reference", workers=1, query_batch_size=1, **options)
    actual = shared_scan.scan(prepared, tmp_path / "shared", workers=2, **options)

    assert actual["complete"]
    assert _hits(actual) == _hits(expected)
    index = runner.read_json(actual["shared_execution"]["index"]["path"])
    assert {shard["index_owner_pid"] for shard in actual["shards"]} == {index["owner_pid"]}
    assert index["owner_pid"] not in {shard["pid"] for shard in actual["shards"]}
    assert actual["queries"] == expected["queries"]


def test_shared_scan_resume_keeps_completed_evidence_and_rejects_changed_index(prepared: Path, tmp_path: Path) -> None:
    output = tmp_path / "shared"
    options = {"partitions": 4, "chunk_residues": 32}
    probe = shared_scan.scan(prepared, output, workers=1, selected_partitions=[0], **options)
    assert not probe["complete"]
    assert probe["execution_complete"]
    old_shards = {(shard["reference"], shard["partition"]): shard["output"] for shard in probe["shards"]}

    complete = shared_scan.scan(prepared, output, workers=2, **options)
    assert complete["complete"]
    assert complete["resumed_partitions"] == len(old_shards)
    for shard in complete["shards"]:
        key = shard["reference"], shard["partition"]
        if key in old_shards:
            assert shard["output"] == old_shards[key]
    resumed = shared_scan.scan(prepared, output, workers=1, **options)
    assert resumed["complete"]
    assert _hits(resumed) == _hits(complete)
    assert resumed["shared_indices"] == complete["shared_indices"]

    index_path = Path(resumed["shared_indices"][0]["path"])
    index = runner.read_json(index_path)
    index["sequence_queries"] -= 1
    runner.write_json(index_path, index)
    with pytest.raises(ValueError):
        shared_scan.scan(prepared, output, workers=1, **options)
