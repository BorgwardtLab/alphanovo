"""Tests for globally shuffled, equal-size Arrow resharding."""

import itertools
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from pyarrow import ipc
from typer.testing import CliRunner

from scripts.preprocessing import reshard

SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64()),
        pa.field("value", pa.float64()),
        pa.field("labels", pa.list_(pa.int16())),
    ]
)
ROWS = [{"id": index, "value": float(index), "labels": [index, index + 1]} for index in range(200)]


def _write_shard(path: Path, rows: list[dict[str, Any]], schema: pa.Schema = SCHEMA) -> None:
    table = pa.Table.from_pylist(rows, schema=schema)
    with path.open("wb") as handle, ipc.new_stream(handle, schema) as writer:
        writer.write_table(table)


def _read_tables(root: Path) -> list[pa.Table]:
    return [ipc.open_stream(str(path)).read_all() for path in sorted((root / "train").glob("*.arrow"))]


@pytest.fixture
def reshard_input(tmp_path: Path) -> Path:
    root = tmp_path / "input"
    train = root / "train"
    train.mkdir(parents=True)
    for index, (start, stop) in enumerate(itertools.pairwise([0, 30, 90, 140, 200])):
        _write_shard(train / f"data-{index:05d}-of-00004.arrow", ROWS[start:stop])
    return root


def _run(
    source: Path,
    output: Path,
    num_shards: int = 8,
    *,
    workers: int = 2,
    buckets: int = 8,
    seed: int = 42,
    scratch_dir: Path | None = None,
) -> None:
    reshard.main(
        source,
        output,
        num_shards,
        workers,
        buckets,
        seed,
        scratch_dir,
        keep_scratch=False,
        split_name="train",
        output_split_name=None,
    )


@pytest.mark.parametrize(
    ("workers", "num_shards", "sizes"),
    [(1, 8, [25] * 8), (2, 8, [25] * 8), (2, 7, [29, 29, 29, 29, 28, 28, 28])],
)
def test_reshard_preserves_rows_schema_and_sizes(
    tmp_path: Path, reshard_input: Path, workers: int, num_shards: int, sizes: list[int]
) -> None:
    """Single- and multi-process paths conserve typed rows and exact shard sizes."""
    output = tmp_path / f"out-{workers}-{num_shards}"
    _run(reshard_input, output, num_shards, workers=workers)
    tables = _read_tables(output)

    assert [table.num_rows for table in tables] == sizes
    assert all(table.schema == SCHEMA for table in tables)
    assert sorted(pa.concat_tables(tables).to_pylist(), key=lambda row: row["id"]) == ROWS
    assert json.loads((output / "dataset_dict.json").read_text())["splits"]["train"]["num_examples"] == 200


def test_reshard_is_global_and_deterministic(tmp_path: Path, reshard_input: Path) -> None:
    outputs = [tmp_path / "first", tmp_path / "second"]
    for output in outputs:
        _run(reshard_input, output, seed=123)
    orders = [[row["id"] for table in _read_tables(output) for row in table.to_pylist()] for output in outputs]

    assert orders[0] == orders[1]
    assert orders[0] != sorted(orders[0])
    assert max(orders[0][:25]) > 150


def test_reshard_preserves_scratch_root(tmp_path: Path, reshard_input: Path) -> None:
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    marker = scratch_root / "unrelated.txt"
    marker.write_text("keep")

    _run(reshard_input, tmp_path / "out", scratch_dir=scratch_root)

    assert list(scratch_root.iterdir()) == [marker]


def test_reshard_detects_scatter_row_loss(tmp_path: Path, reshard_input: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = reshard._scatter_worker

    def miscount(args):
        rows, counts = original(args)
        counts[0] -= 1
        return rows, counts

    monkeypatch.setattr(reshard, "_scatter_worker", miscount)
    with pytest.raises(RuntimeError, match="Scatter row conservation failed"):
        _run(reshard_input, tmp_path / "out", workers=1)


def test_symlink_splits_validates_sources_and_refuses_real_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, output = tmp_path / "input", tmp_path / "output"
    for split in ("validation", "test", "benchmark_holdout"):
        (source / split).mkdir(parents=True)
        _write_shard(source / split / "data-00000-of-00001.arrow", ROWS[:1])
    output.mkdir()
    validated = []
    monkeypatch.setattr(reshard, "validate_arrow_split_isolation_windows", lambda path: validated.append(path.name))

    reshard._symlink_splits(source, output)

    assert validated == ["benchmark_holdout", "test", "validation"]
    assert all((output / split).is_symlink() for split in validated)
    (output / "validation").unlink()
    (output / "validation").mkdir()
    with pytest.raises(FileExistsError, match="Refusing to replace real directory"):
        reshard._symlink_splits(source, output)


def test_reshard_warns_on_incomplete_isolation_windows(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            pa.field("isolation_window_target_mz", pa.float64()),
            pa.field("isolation_window_lower_offset", pa.float64()),
            pa.field("isolation_window_upper_offset", pa.float64()),
        ]
    )
    source = tmp_path / "input"
    (source / "train").mkdir(parents=True)
    _write_shard(
        source / "train" / "data-00000-of-00001.arrow",
        [
            {
                "isolation_window_target_mz": 500.1,
                "isolation_window_lower_offset": float("nan"),
                "isolation_window_upper_offset": 0.6,
            }
        ],
        schema,
    )
    output = tmp_path / "output"

    _run(source, output, 1, workers=1, buckets=1)

    assert "missing or invalid isolation window" in (output / "reshard.log").read_text()


def test_cli_rejects_zero_cardinality(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        reshard.app,
        ["--input", str(tmp_path / "input"), "--output", str(tmp_path / "output"), "--buckets", "0"],
    )

    assert result.exit_code == 2
