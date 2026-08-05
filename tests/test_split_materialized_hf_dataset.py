"""Tests for filtering and splitting materialized Arrow shards."""

import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from scripts.preprocessing.split_materialized_hf_dataset import split_materialized_hf_dataset

SCHEMA = pa.schema(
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
ROWS = [
    (0, "run_000", "HCD", 0.9, 0.85),
    (1, "run_001", "ETD", 0.8, 0.70),
    (2, "run_002", "CID", 0.5, 0.10),
    (3, "run_003", "ETD/HCD", 0.7, 0.50),
    (4, "run_004", "HCD", 0.05, 0.90),
    (5, "run_005", "etd", 0.3, 0.20),
]


def _table(rows: list[tuple]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "spec_idx": spec_idx,
                "metadata_raw_name": raw_name,
                "activation": activation,
                "pif": pif,
                "sequence_coverage": coverage,
                "sequence": f"PEPTIDE{spec_idx}",
                "mzs": [100.0, 200.0],
                "intensities": [1.0, 2.0],
            }
            for spec_idx, raw_name, activation, pif, coverage in rows
        ],
        schema=SCHEMA,
    )


def _write_arrow(path: Path, table: pa.Table) -> None:
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _write_validation(path: Path, raw_names: list[str]) -> None:
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library").create_group("precursor_df")
        precursor.create_dataset("metadata_raw_name", data=raw_names, dtype=h5py.string_dtype())


@pytest.fixture
def split_case(tmp_path: Path) -> tuple[Path, Path]:
    input_root = tmp_path / "input"
    precursor_dir = input_root / "precursor"
    precursor_dir.mkdir(parents=True)
    _write_arrow(precursor_dir / "data-00000.arrow", _table(ROWS[:3]))
    _write_arrow(precursor_dir / "data-00001.arrow", _table(ROWS[3:]))
    validation_dir = tmp_path / "validation"
    validation_dir.mkdir()
    _write_validation(validation_dir / "keys.hdf", ["run_001", "run_004"])
    return input_root, validation_dir


def _read_rows(root: Path, split: str) -> list[dict]:
    rows = []
    for path in sorted((root / split).glob("data-*.arrow")):
        with path.open("rb") as handle:
            rows.extend(ipc.open_stream(handle).read_all().to_pylist())
    return rows


def _run(tmp_path: Path, split_case, output_name: str = "output", **kwargs) -> tuple[list[str], list[str], dict]:
    input_root, validation_dir = split_case
    output = tmp_path / output_name
    split_materialized_hf_dataset(
        input_root,
        output,
        validation_dir,
        rows_per_shard=2,
        **kwargs,
    )
    train = sorted(row["metadata_raw_name"] for row in _read_rows(output, "train"))
    validation = sorted(row["metadata_raw_name"] for row in _read_rows(output, "validation"))
    metadata = json.loads((output / "dataset_dict.json").read_text())["splits"]
    return train, validation, metadata


def test_split_routes_rows_and_materializes_empty_test(tmp_path: Path, split_case) -> None:
    single = _run(tmp_path, split_case, "single", workers=1)
    multi = _run(tmp_path, split_case, "multi", workers=2)
    train, validation, metadata = single

    assert multi == single
    assert train == ["run_000", "run_002", "run_003", "run_005"]
    assert validation == ["run_001", "run_004"]
    assert metadata == {
        "train": {"num_examples": 4},
        "validation": {"num_examples": 2},
        "test": {"num_examples": 0},
    }
    assert _read_rows(tmp_path / "single", "test") == _read_rows(tmp_path / "multi", "test") == []


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"exclude_etd": True}, ["run_000", "run_002", "run_004"]),
        ({"min_pif": 0.1}, ["run_000", "run_001", "run_002", "run_003", "run_005"]),
        ({"exclude_etd": True, "min_pif": 0.1}, ["run_000", "run_002"]),
        ({"min_sequence_coverage": 0.25}, ["run_000", "run_001", "run_003", "run_004"]),
    ],
)
def test_filters(tmp_path: Path, split_case, options: dict, expected: list[str]) -> None:
    train, validation, metadata = _run(tmp_path, split_case, **options)

    assert sorted(train + validation) == expected
    assert metadata["train"]["num_examples"] + metadata["validation"]["num_examples"] == len(expected)


def test_empty_validation_still_has_a_typed_shard(tmp_path: Path, split_case) -> None:
    input_root, validation_dir = split_case
    _write_validation(validation_dir / "keys.hdf", ["absent"])
    output = tmp_path / "empty_validation"

    split_materialized_hf_dataset(input_root, output, validation_dir)

    path = output / "validation" / "data-00000-of-00001.arrow"
    with path.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    assert table.schema == SCHEMA
    assert table.num_rows == 0


def test_incomplete_isolation_windows_warn_but_split(tmp_path: Path, capsys) -> None:
    schema = pa.schema(
        [
            *SCHEMA,
            pa.field("isolation_window_target_mz", pa.float64()),
            pa.field("isolation_window_lower_offset", pa.float64()),
            pa.field("isolation_window_upper_offset", pa.float64()),
        ]
    )
    input_root = tmp_path / "input"
    (input_root / "precursor").mkdir(parents=True)
    row = (
        _table(ROWS[:1])
        .append_column("isolation_window_target_mz", [[500.1]])
        .append_column("isolation_window_lower_offset", [[np.nan]])
        .append_column("isolation_window_upper_offset", [[0.6]])
    )
    _write_arrow(input_root / "precursor" / "data-00000.arrow", row.cast(schema))
    validation_dir = tmp_path / "validation"
    validation_dir.mkdir()
    _write_validation(validation_dir / "keys.hdf", ["absent"])

    split_materialized_hf_dataset(input_root, tmp_path / "output", validation_dir)

    captured = capsys.readouterr()
    assert "missing or invalid isolation window" in captured.out + captured.err
