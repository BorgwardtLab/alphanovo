"""Tests for splitting materialized HF precursor shards into train/val/test."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "preprocessing" / "split_materialized_hf_dataset.py"


def _rows_to_columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {key: [row[key] for row in rows] for key in rows[0]}


def _write_arrow_shard(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pydict(_rows_to_columns(rows), schema=schema)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _write_validation_hdf(path: Path, raw_names: list[str]) -> None:
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library").create_group("precursor_df")
        data = np.asarray(raw_names, dtype=object)
        precursor.create_dataset("metadata_raw_name", data=data, dtype=h5py.string_dtype("utf-8"))


def _read_split_rows(root: Path, split_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / split_name).glob("*.arrow")):
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            rows.extend(reader.read_all().to_pylist())
    return rows


@pytest.fixture
def precursor_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("spec_idx", pa.int64()),
            pa.field("metadata_raw_name", pa.string()),
            pa.field("activation", pa.string()),
            pa.field("pif", pa.float64()),
            pa.field("sequence_coverage", pa.float64()),
            pa.field("sequence", pa.string()),
            pa.field("mzs", pa.list_(pa.float32())),
            pa.field("intensities", pa.list_(pa.float32())),
        ]
    )


@pytest.fixture
def precursor_rows() -> list[dict[str, Any]]:
    return [
        {
            "spec_idx": 0,
            "metadata_raw_name": "run_000",
            "activation": "HCD",
            "pif": 0.9,
            "sequence_coverage": 0.85,
            "sequence": "PEPTIDE",
            "mzs": [100.0, 200.0],
            "intensities": [1.0, 2.0],
        },
        {
            "spec_idx": 1,
            "metadata_raw_name": "run_001",
            "activation": "ETD",
            "pif": 0.8,
            "sequence_coverage": 0.70,
            "sequence": "PEPTIDER",
            "mzs": [101.0, 201.0],
            "intensities": [1.1, 2.1],
        },
        {
            "spec_idx": 2,
            "metadata_raw_name": "run_002",
            "activation": "CID",
            "pif": 0.5,
            "sequence_coverage": 0.10,
            "sequence": "ACDEFG",
            "mzs": [102.0, 202.0],
            "intensities": [1.2, 2.2],
        },
        {
            "spec_idx": 3,
            "metadata_raw_name": "run_003",
            "activation": "ETD/HCD",
            "pif": 0.7,
            "sequence_coverage": 0.50,
            "sequence": "LMNPQR",
            "mzs": [103.0, 203.0],
            "intensities": [1.3, 2.3],
        },
        {
            "spec_idx": 4,
            "metadata_raw_name": "run_004",
            "activation": "HCD",
            "pif": 0.05,
            "sequence_coverage": 0.90,
            "sequence": "STVWY",
            "mzs": [104.0, 204.0],
            "intensities": [1.4, 2.4],
        },
        {
            "spec_idx": 5,
            "metadata_raw_name": "run_005",
            "activation": "etd",
            "pif": 0.3,
            "sequence_coverage": 0.20,
            "sequence": "MAGNET",
            "mzs": [105.0, 205.0],
            "intensities": [1.5, 2.5],
        },
    ]


@pytest.fixture
def materialized_input_root(tmp_path: Path, precursor_rows: list[dict[str, Any]], precursor_schema: pa.Schema) -> Path:
    root = tmp_path / "materialized_input"
    precursor_dir = root / "precursor"
    precursor_dir.mkdir(parents=True, exist_ok=True)

    _write_arrow_shard(precursor_dir / "data-00000-of-00002.arrow", precursor_rows[:3], precursor_schema)
    _write_arrow_shard(precursor_dir / "data-00001-of-00002.arrow", precursor_rows[3:], precursor_schema)
    return root


@pytest.fixture
def v07_validation_dir(tmp_path: Path) -> Path:
    validation_dir = tmp_path / "filtered_validation" / "individual"
    validation_dir.mkdir(parents=True, exist_ok=True)
    _write_validation_hdf(validation_dir / "validation_a.hdf", ["run_001"])
    _write_validation_hdf(validation_dir / "validation_b.hdf", ["run_004", "run_004"])
    return validation_dir


def test_split_materialized_hf_dataset_warns_on_incomplete_isolation_windows(
    tmp_path: Path,
    precursor_schema: pa.Schema,
    v07_validation_dir: Path,
) -> None:
    """Splitting warns and still materializes output shards when isolation windows are incomplete."""
    schema = pa.schema(
        [
            *precursor_schema,
            pa.field("isolation_window_target_mz", pa.float64()),
            pa.field("isolation_window_lower_offset", pa.float64()),
            pa.field("isolation_window_upper_offset", pa.float64()),
        ]
    )
    root = tmp_path / "materialized_bad_iso"
    precursor_dir = root / "precursor"
    precursor_dir.mkdir(parents=True)
    row = {
        "spec_idx": 0,
        "metadata_raw_name": "run_000",
        "activation": "HCD",
        "pif": 0.9,
        "sequence_coverage": 0.85,
        "sequence": "PEPTIDE",
        "mzs": [100.0, 200.0],
        "intensities": [1.0, 2.0],
        "isolation_window_target_mz": 500.1,
        "isolation_window_lower_offset": float("nan"),
        "isolation_window_upper_offset": 0.6,
    }
    _write_arrow_shard(precursor_dir / "data-00000-of-00001.arrow", [row], schema)

    output = tmp_path / "hf_split_bad_iso"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--input",
            str(root),
            "--output",
            str(output),
            "--validation-hdf-dir",
            str(v07_validation_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "missing or invalid isolation window" in result.stdout + result.stderr
    assert list(output.rglob("*.arrow"))


def test_split_materialized_hf_dataset_cli(
    tmp_path: Path,
    materialized_input_root: Path,
    v07_validation_dir: Path,
) -> None:
    output_root = tmp_path / "hf_split_output"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(materialized_input_root),
        "--output",
        str(output_root),
        "--validation-hdf-dir",
        str(v07_validation_dir),
        "--rows-per-shard",
        "2",
    ]
    subprocess.run(command, check=True)  # noqa: S603

    train_shards = sorted((output_root / "train").glob("*.arrow"))
    validation_shards = sorted((output_root / "validation").glob("*.arrow"))
    test_shards = sorted((output_root / "test").glob("*.arrow"))
    assert [path.name for path in train_shards] == ["data-00000-of-00002.arrow", "data-00001-of-00002.arrow"]
    assert [path.name for path in validation_shards] == ["data-00000-of-00001.arrow"]
    assert [path.name for path in test_shards] == ["data-00000-of-00001.arrow"]

    train_rows = _read_split_rows(output_root, "train")
    validation_rows = _read_split_rows(output_root, "validation")
    test_rows = _read_split_rows(output_root, "test")

    assert [row["metadata_raw_name"] for row in train_rows] == ["run_000", "run_002", "run_003", "run_005"]
    assert [row["metadata_raw_name"] for row in validation_rows] == ["run_001", "run_004"]
    assert test_rows == []

    dataset_dict = json.loads((output_root / "dataset_dict.json").read_text())
    assert dataset_dict == {
        "splits": {
            "train": {"num_examples": 4},
            "validation": {"num_examples": 2},
            "test": {"num_examples": 0},
        }
    }

    assert len(train_rows) + len(validation_rows) == 6


def test_split_materialized_hf_dataset_cli_exclude_etd(
    tmp_path: Path,
    materialized_input_root: Path,
    v07_validation_dir: Path,
) -> None:
    output_root = tmp_path / "hf_split_output_no_etd"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(materialized_input_root),
        "--output",
        str(output_root),
        "--validation-hdf-dir",
        str(v07_validation_dir),
        "--rows-per-shard",
        "2",
        "--exclude-etd",
    ]
    subprocess.run(command, check=True)  # noqa: S603

    train_rows = _read_split_rows(output_root, "train")
    validation_rows = _read_split_rows(output_root, "validation")
    test_rows = _read_split_rows(output_root, "test")

    assert [row["metadata_raw_name"] for row in train_rows] == ["run_000", "run_002"]
    assert [row["metadata_raw_name"] for row in validation_rows] == ["run_004"]
    assert test_rows == []

    dataset_dict = json.loads((output_root / "dataset_dict.json").read_text())
    assert dataset_dict == {
        "splits": {
            "train": {"num_examples": 2},
            "validation": {"num_examples": 1},
            "test": {"num_examples": 0},
        }
    }


def test_split_min_pif_filtering(
    tmp_path: Path,
    materialized_input_root: Path,
    v07_validation_dir: Path,
) -> None:
    """Rows with pif < min_pif are dropped."""
    output_root = tmp_path / "hf_split_output_pif"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(materialized_input_root),
        "--output",
        str(output_root),
        "--validation-hdf-dir",
        str(v07_validation_dir),
        "--rows-per-shard",
        "10",
        "--min-pif",
        "0.1",
    ]
    subprocess.run(command, check=True)  # noqa: S603

    train_rows = _read_split_rows(output_root, "train")
    validation_rows = _read_split_rows(output_root, "validation")

    train_names = [row["metadata_raw_name"] for row in train_rows]
    val_names = [row["metadata_raw_name"] for row in validation_rows]

    assert "run_004" not in train_names
    assert "run_004" not in val_names
    assert "run_001" in val_names
    assert len(train_rows) + len(validation_rows) == 5

    dataset_dict = json.loads((output_root / "dataset_dict.json").read_text())
    assert dataset_dict["splits"]["train"]["num_examples"] + dataset_dict["splits"]["validation"]["num_examples"] == 5


def test_split_min_pif_with_exclude_etd(
    tmp_path: Path,
    materialized_input_root: Path,
    v07_validation_dir: Path,
) -> None:
    """PIF filtering combines correctly with ETD exclusion."""
    output_root = tmp_path / "hf_split_output_pif_etd"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(materialized_input_root),
        "--output",
        str(output_root),
        "--validation-hdf-dir",
        str(v07_validation_dir),
        "--rows-per-shard",
        "10",
        "--exclude-etd",
        "--min-pif",
        "0.1",
    ]
    subprocess.run(command, check=True)  # noqa: S603

    train_rows = _read_split_rows(output_root, "train")
    validation_rows = _read_split_rows(output_root, "validation")

    all_names = [r["metadata_raw_name"] for r in train_rows + validation_rows]
    assert sorted(all_names) == ["run_000", "run_002"]


def test_split_min_sequence_coverage_filtering(
    tmp_path: Path,
    materialized_input_root: Path,
    v07_validation_dir: Path,
) -> None:
    """Rows with sequence_coverage < threshold are dropped."""
    output_root = tmp_path / "hf_split_output_seqcov"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(materialized_input_root),
        "--output",
        str(output_root),
        "--validation-hdf-dir",
        str(v07_validation_dir),
        "--rows-per-shard",
        "10",
        "--min-sequence-coverage",
        "0.25",
    ]
    subprocess.run(command, check=True)  # noqa: S603

    train_rows = _read_split_rows(output_root, "train")
    validation_rows = _read_split_rows(output_root, "validation")

    all_names = sorted(r["metadata_raw_name"] for r in train_rows + validation_rows)
    assert "run_002" not in all_names
    assert "run_005" not in all_names
    assert len(train_rows) + len(validation_rows) == 4


def test_split_materialized_hf_dataset_cli_workers(
    tmp_path: Path,
    materialized_input_root: Path,
    v07_validation_dir: Path,
) -> None:
    """Verify that --workers 2 produces the same results as single-process."""
    output_root = tmp_path / "hf_split_output_workers"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(materialized_input_root),
        "--output",
        str(output_root),
        "--validation-hdf-dir",
        str(v07_validation_dir),
        "--rows-per-shard",
        "2",
        "--workers",
        "2",
    ]
    subprocess.run(command, check=True)  # noqa: S603

    train_rows = _read_split_rows(output_root, "train")
    validation_rows = _read_split_rows(output_root, "validation")
    test_rows = _read_split_rows(output_root, "test")

    assert sorted(r["metadata_raw_name"] for r in train_rows) == [
        "run_000",
        "run_002",
        "run_003",
        "run_005",
    ]
    assert sorted(r["metadata_raw_name"] for r in validation_rows) == [
        "run_001",
        "run_004",
    ]
    assert test_rows == []
    assert len(train_rows) + len(validation_rows) == 6

    dataset_dict = json.loads((output_root / "dataset_dict.json").read_text())
    assert dataset_dict["splits"]["train"]["num_examples"] == 4
    assert dataset_dict["splits"]["validation"]["num_examples"] == 2
    assert dataset_dict["splits"]["test"]["num_examples"] == 0
