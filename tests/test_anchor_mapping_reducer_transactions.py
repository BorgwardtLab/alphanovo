import csv
import sqlite3
from pathlib import Path

import pytest

from outputs import anchor_mapping_runner as runner


def _write_shard(path: Path, rows: list[dict[str, object]]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=runner.HIT_HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return runner.identity(path)


def _row(pattern_id: int, taxid: int, mass: int) -> dict[str, object]:
    return {
        "pattern_id": pattern_id,
        "taxid": taxid,
        "neutral_mass_units": mass,
        "protein": "protein",
        "start": 0,
        "end": 7,
        "oxidations": 0,
        "acetylated": 0,
        "occurrences": 1,
    }


def _reduce_shards(path: Path, records: list[dict], commit_shards: int) -> tuple[list[tuple], sqlite3.Connection]:
    connection = runner._fresh_reduction_database(path)
    connection.execute(
        "CREATE TABLE hits(kind TEXT NOT NULL,pattern_id INTEGER NOT NULL,taxid INTEGER NOT NULL,"
        "mass INTEGER NOT NULL,PRIMARY KEY(kind,pattern_id,taxid,mass))"
    )
    runner._ingest_hit_shards(connection, "uniref100", records, commit_shards)
    rows = connection.execute("SELECT kind,pattern_id,taxid,mass FROM hits ORDER BY 1,2,3,4").fetchall()
    return rows, connection


def test_batched_transactions_preserve_exact_deduplicated_hits(tmp_path: Path) -> None:
    records = [
        _write_shard(tmp_path / "shards/0.tsv", [_row(1, 11, 100), _row(2, 22, 200)]),
        _write_shard(tmp_path / "shards/1.tsv", [_row(1, 11, 100), _row(3, 33, 300)]),
        _write_shard(tmp_path / "shards/2.tsv", [_row(4, 44, 400)]),
    ]

    per_shard, first = _reduce_shards(tmp_path / "per-shard.sqlite", records, commit_shards=1)
    batched, second = _reduce_shards(tmp_path / "batched.sqlite", records, commit_shards=128)
    first.close()
    second.close()

    assert (
        batched
        == per_shard
        == [
            ("uniref100", 1, 11, 100),
            ("uniref100", 2, 22, 200),
            ("uniref100", 3, 33, 300),
            ("uniref100", 4, 44, 400),
        ]
    )


def test_transient_database_disables_rollback_journaling(tmp_path: Path) -> None:
    path = tmp_path / "building.sqlite"
    connection = runner._fresh_reduction_database(path)

    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "off"
    assert connection.execute("PRAGMA synchronous").fetchone()[0] == 0
    connection.execute("CREATE TABLE values_table(value INTEGER PRIMARY KEY)")
    connection.execute("INSERT INTO values_table VALUES(1)")
    connection.commit()
    connection.close()

    assert path.is_file()
    assert not Path(f"{path}-journal").exists()
    assert not Path(f"{path}-wal").exists()
    assert not Path(f"{path}-shm").exists()


def test_fresh_reduction_database_removes_stale_database_and_sidecars(tmp_path: Path) -> None:
    path = tmp_path / "building.sqlite"
    path.write_text("stale")
    for suffix in ("-journal", "-wal", "-shm"):
        Path(f"{path}{suffix}").write_text("stale")

    connection = runner._fresh_reduction_database(path)
    connection.execute("CREATE TABLE rebuilt(value INTEGER)")
    connection.commit()
    connection.close()

    assert path.is_file()
    assert path.read_bytes().startswith(b"SQLite format 3")
    assert all(not Path(f"{path}{suffix}").exists() for suffix in ("-journal", "-wal", "-shm"))


def test_reduction_rejects_nonpositive_commit_batch(tmp_path: Path) -> None:
    path = tmp_path / "building.sqlite"
    connection = runner._fresh_reduction_database(path)
    connection.execute(
        "CREATE TABLE hits(kind TEXT NOT NULL,pattern_id INTEGER NOT NULL,taxid INTEGER NOT NULL,"
        "mass INTEGER NOT NULL,PRIMARY KEY(kind,pattern_id,taxid,mass))"
    )

    with pytest.raises(ValueError, match="at least one shard"):
        runner._ingest_hit_shards(connection, "uniref100", [], commit_shards=0)
    connection.close()
