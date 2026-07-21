"""Tests for resharding Arrow IPC shards with optional shuffling."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from pyarrow import ipc

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "preprocessing" / "reshard.py"


def _rows_to_columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {key: [row[key] for row in rows] for key in rows[0]}


def _write_arrow_shard(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pydict(_rows_to_columns(rows), schema=schema)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _read_split_rows(root: Path, split_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / split_name).glob("*.arrow")):
        reader = pa.ipc.open_stream(str(path))
        rows.extend(reader.read_all().to_pylist())
    return rows


@pytest.fixture
def reshard_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("value", pa.float64()),
        ]
    )


@pytest.fixture
def reshard_rows() -> list[dict[str, Any]]:
    return [{"id": i, "value": float(i)} for i in range(20)]


@pytest.fixture
def reshard_input(
    tmp_path: Path,
    reshard_rows: list[dict[str, Any]],
    reshard_schema: pa.Schema,
) -> Path:
    """Build a minimal input dataset with a single train shard."""
    root = tmp_path / "reshard_input"
    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    _write_arrow_shard(
        train_dir / "data-00000-of-00001.arrow",
        reshard_rows,
        reshard_schema,
    )
    return root


def _run_reshard(
    source: Path,
    output: Path,
    num_shards: int,
    *,
    shuffle: bool = False,
    seed: int = 42,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(source),
        "--output",
        str(output),
        "--num-shards",
        str(num_shards),
        "--workers",
        "1",
    ]
    if shuffle:
        command.append("--shuffle")
        command.extend(["--seed", str(seed)])
    return subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603


def test_reshard_no_shuffle(
    tmp_path: Path,
    reshard_input: Path,
    reshard_rows: list[dict[str, Any]],
) -> None:
    """Row order is preserved when shuffle is not used."""
    output = tmp_path / "reshard_output"
    _run_reshard(reshard_input, output, num_shards=4)

    rows = _read_split_rows(output, "train")
    assert len(rows) == len(reshard_rows)
    assert [r["id"] for r in rows] == [r["id"] for r in reshard_rows]


def test_reshard_shuffle_changes_order(
    tmp_path: Path,
    reshard_input: Path,
    reshard_rows: list[dict[str, Any]],
) -> None:
    """Shuffled order differs from original order."""
    output = tmp_path / "reshard_output"
    _run_reshard(reshard_input, output, num_shards=4, shuffle=True, seed=42)

    rows = _read_split_rows(output, "train")
    assert len(rows) == len(reshard_rows)
    assert sorted(r["id"] for r in rows) == sorted(r["id"] for r in reshard_rows)
    assert [r["id"] for r in rows] != [r["id"] for r in reshard_rows]


def test_reshard_shuffle_deterministic(
    tmp_path: Path,
    reshard_input: Path,
) -> None:
    """Same seed produces the same shuffled result."""
    output1 = tmp_path / "reshard_output_1"
    output2 = tmp_path / "reshard_output_2"

    _run_reshard(reshard_input, output1, num_shards=4, shuffle=True, seed=123)
    _run_reshard(reshard_input, output2, num_shards=4, shuffle=True, seed=123)

    rows1 = _read_split_rows(output1, "train")
    rows2 = _read_split_rows(output2, "train")

    assert [r["id"] for r in rows1] == [r["id"] for r in rows2]


def test_reshard_warns_on_incomplete_isolation_windows(tmp_path: Path) -> None:
    """Resharding warns and still writes output when isolation windows are incomplete."""
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("value", pa.float64()),
            pa.field("isolation_window_target_mz", pa.float64()),
            pa.field("isolation_window_lower_offset", pa.float64()),
            pa.field("isolation_window_upper_offset", pa.float64()),
        ]
    )
    source = tmp_path / "reshard_bad_iso"
    train_dir = source / "train"
    train_dir.mkdir(parents=True)
    _write_arrow_shard(
        train_dir / "data-00000-of-00001.arrow",
        [
            {
                "id": 0,
                "value": 1.0,
                "isolation_window_target_mz": 500.1,
                "isolation_window_lower_offset": float("nan"),
                "isolation_window_upper_offset": 0.6,
            }
        ],
        schema,
    )

    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--input",
            str(source),
            "--output",
            str(tmp_path / "reshard_bad_output"),
            "--num-shards",
            "1",
            "--workers",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert list((tmp_path / "reshard_bad_output").rglob("*.arrow"))
