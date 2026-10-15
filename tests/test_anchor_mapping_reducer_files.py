"""Native evidence reduction preserves exact windows and exhaustive distinct hits."""

import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from outputs import anchor_mapping_runner as runner


def _write_shard(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=runner.HIT_HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return runner.identity(path)


def _row(pattern: int, taxid: int, mass: int) -> dict:
    return dict(zip(runner.HIT_HEADER, (pattern, taxid, mass, "protein", 0, 7, 0, 0, 1), strict=True))


def test_distinct_native_hits_are_order_independent_and_retain_all_masses(tmp_path):
    records = [
        _write_shard(tmp_path / "0.tsv", [_row(1, 11, 100), _row(2, 22, 200)]),
        _write_shard(tmp_path / "1.tsv", [_row(1, 11, 100), _row(1, 11, 101), _row(3, 33, 300)]),
    ]
    first = runner._ingest_hit_shards("uniref100", records, tmp_path / "first.parquet", 1)
    second = runner._ingest_hit_shards("uniref100", list(reversed(records)), tmp_path / "second.parquet", 1)
    expected = [
        {"kind": "uniref100", "pattern_id": pattern, "taxid": taxid, "mass": mass}
        for pattern, taxid, mass in ((1, 11, 100), (1, 11, 101), (2, 22, 200), (3, 33, 300))
    ]
    assert pq.read_table(first).to_pylist() == pq.read_table(second).to_pylist() == expected


def test_native_ingestion_rejects_invalid_provenance_before_dedup(tmp_path):
    valid = _row(1, 11, 100)
    record = _write_shard(tmp_path / "hits.tsv", [valid, {**valid, "protein": ""}])
    with pytest.raises(ValueError, match="provenance"):
        runner._ingest_hit_shards("uniref100", [record], tmp_path / "hits.parquet", 1)
    assert not (tmp_path / "hits.parquet").exists()


def test_native_windows_are_closed_and_applied_to_each_owner(tmp_path):
    preparation = tmp_path / "preparation"
    preparation.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    pattern = dict(zip(runner.PATTERN_SCHEMA.names, (0, "x", "[]", "[]", "A", 0, "[]", "ready"), strict=True))
    pq.write_table(pa.Table.from_pylist([pattern], schema=runner.PATTERN_SCHEMA), preparation / "patterns.parquet")
    windows = [
        {"owner_id": 1, "pattern_id": 0, "low": 100, "high": 110},
        {"owner_id": 2, "pattern_id": 0, "low": 109, "high": 111},
    ]
    pq.write_table(pa.Table.from_pylist(windows, schema=runner.WINDOW_SCHEMA), preparation / "windows.parquet")
    records = [
        _write_shard(
            tmp_path / "uniref/0.tsv", [_row(0, 11, 100), _row(0, 12, 110), _row(0, 13, 111), _row(0, 14, 112)]
        )
    ]
    stats = tmp_path / "stats.json"
    runner.write_json(stats, {})
    reference = runner.identity(tmp_path / "uniref/0.tsv")
    prepared = {
        "files": {name: runner.identity(preparation / name) for name in ("patterns.parquet", "windows.parquet")},
        "references": {"uniref100": reference},
    }
    scan = {
        "sample_fraction": 1.0,
        "shards": 1,
        "references": {
            "uniref100": {
                "identity": reference,
                "directory": str(tmp_path / "uniref"),
                "execution_complete": True,
                "complete": True,
                "shard_files": records,
                "stats_identity": runner.identity(stats),
            }
        },
    }
    evidence, complete, _ = runner._reduce_scan_hits(work, scan, prepared, 1)
    assert complete == {"uniref100": True, "uhgp90": False}
    assert pq.read_table(evidence["owner_taxa"]).to_pylist() == [
        {"owner_id": 1, "taxid": 11},
        {"owner_id": 1, "taxid": 12},
        {"owner_id": 2, "taxid": 12},
        {"owner_id": 2, "taxid": 13},
    ]
    assert pq.read_table(evidence["owner_presence"]).num_rows == 0


def test_native_file_preparation_keeps_unseeded_owners_and_dense_seeded_ids(tmp_path):
    profile = runner.mass_profile()
    seeds = {"prove": runner.invariant_prover(profile), "minimum": 1, "proofs": {}}
    destination = tmp_path / "prepared"
    destination.mkdir()
    rows = []
    for index, (sequence, source) in enumerate((("GA", "catalogue"), ("AW", "appended")), start=1):
        masses = [profile[f"AA_{residue}"] for residue in sequence]
        mass = (sum(masses) + profile["WATER"]) / runner.SCALE
        rows.append(
            {
                "sample": "run",
                "source": source,
                "spectrum": f"run.{index}.{index}.2",
                "norm": sequence,
                "search_arm": "uhgp90_standard",
                "observed_neutral_mass": mass,
                "interval_sequences": list(sequence),
                "interval_mass_units": masses,
            }
        )
    with runner.NativeGraphBuilder(destination, seeds, 1) as graph:
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"sample": "run", "norm": row["norm"], "source": row["source"]}
                    for row in sorted(rows, key=lambda row: row["norm"])
                ],
                schema=runner.POPULATION_SCHEMA,
            ),
            graph.output / "population.parquet",
        )
        graph.scope = [
            {
                "sample": "run",
                "source": source,
                "complete": True,
                "accepted": 1,
                "emitted": 1,
                "missing": 0,
                "sampled": 0,
            }
            for source in ("catalogue", "appended")
        ]
        graph.ingest(reversed(rows), complete=True)
        result = graph.finish(profile)
    assert result["owners"] == 2
    assert result["patterns"] == 2
    assert result["searchable_patterns"] == 1
    assert result["missing_population_memberships"] == 0
    patterns = pq.read_table(destination / "patterns.parquet").to_pylist()
    assert [(row["pattern_id"], row["status"]) for row in patterns] == [(0, "ready"), (1, "no_seed")]
    owners = pq.read_table(destination / "owners.parquet").to_pylist()
    assert [(row["owner_id"], row["norm"], row["pattern_id"], row["search_arm"]) for row in owners] == [
        (0, "GA", 0, "uhgp90_standard"),
        (1, "AW", 1, "uhgp90_standard"),
    ]
    with (destination / "queries.tsv").open() as stream:
        native = list(csv.reader(stream, delimiter="\t"))
    assert native[0] == runner.QUERY_HEADER
    assert len(native) == 2
    assert native[1][:3] == ["0", "A", "1"]
    assert pq.read_table(destination / "windows.parquet").num_rows == 8
    assert {path.name for path in destination.iterdir()} == {*runner.NATIVE_FILES, "queries.tsv", "mass_profile.tsv"}
