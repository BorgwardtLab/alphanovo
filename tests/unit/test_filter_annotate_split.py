"""Tests for the long-fragment-table gather and split."""

import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.utils.fragment_reader import FragmentReader, build_fragment_index
from scripts.preprocessing.filter_annotate_split import (
    _TRAIN,
    _VALIDATION,
    _sequence_pool_mask,
    assign_splits,
    gather_precursors,
    main,
    output_schema,
    parse_holdout_option,
)


def _write_arrow(path: Path, table: pa.Table) -> None:
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _read_split(root: Path, split: str) -> list[dict]:
    rows = []
    for path in sorted((root / split).glob("data-*.arrow")):
        with path.open("rb") as handle:
            rows.extend(ipc.open_stream(handle).read_all().to_pylist())
    return sorted(rows, key=lambda row: row["sequence"])


@pytest.fixture
def fragment_data(tmp_path: Path) -> tuple[list, dict[str, np.ndarray]]:
    rows = {
        "mz": np.arange(12, dtype=np.float32) * 10,
        "intensity": np.arange(12, dtype=np.float32) + 1,
        "type": np.array([98, 255, 255, 255, 121, 255, 255, 255, 98, 255, 255, 255], dtype=np.uint8),
        "charge": np.array([1, 255, 255, 255, 1, 255, 255, 255, 1, 255, 255, 255], dtype=np.uint8),
        "number": np.array([1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255], dtype=np.uint8),
    }
    directory = tmp_path / "fragment"
    directory.mkdir()
    for shard in range(3):
        start = shard * 4
        _write_arrow(
            directory / f"data-{shard:05d}.arrow", pa.table({k: v[start : start + 4] for k, v in rows.items()})
        )
    return build_fragment_index(directory, tmp_path / "index.json", workers=1), rows


def test_gather_crosses_shards_and_skips_fragment_gaps(fragment_data) -> None:
    index, rows = fragment_data
    precursor = pa.table(
        {
            "flat_frag_start_idx": pa.array([0, 8], type=pa.int64()),
            "flat_frag_stop_idx": pa.array([4, 12], type=pa.int64()),
            "sequence": ["AAAA", "BBBB"],
            "mod_seq_charge_hash": [1, 2],
        }
    )
    schema = output_schema(precursor.schema)
    gathered = gather_precursors(precursor, FragmentReader(index), schema)

    assert gathered.schema == pa.schema(
        [
            pa.field("sequence", pa.string()),
            pa.field("mod_seq_charge_hash", pa.int64()),
            pa.field("mzs", pa.list_(pa.float32())),
            pa.field("intensities", pa.list_(pa.float32())),
            pa.field("fragment_types", pa.list_(pa.uint8())),
            pa.field("fragment_charges", pa.list_(pa.uint8())),
            pa.field("fragment_numbers", pa.list_(pa.uint8())),
        ]
    )
    assert gathered["mzs"].to_pylist() == [rows["mz"][:4].tolist(), rows["mz"][8:].tolist()]
    assert gathered["fragment_types"].to_pylist() == [rows["type"][:4].tolist(), rows["type"][8:].tolist()]


def test_gather_rejects_unordered_precursors(fragment_data) -> None:
    index, _ = fragment_data
    precursor = pa.table(
        {
            "flat_frag_start_idx": pa.array([8, 0], type=pa.int64()),
            "flat_frag_stop_idx": pa.array([12, 4], type=pa.int64()),
            "sequence": ["AAAA", "BBBB"],
        }
    )
    with pytest.raises(RuntimeError, match="not ordered"):
        gather_precursors(precursor, FragmentReader(index), output_schema(precursor.schema))


def test_holdout_normalizes_case_and_il(tmp_path: Path) -> None:
    pool_path = tmp_path / "pool.txt"
    pool_path.write_text("peptide\n")
    spec = parse_holdout_option(f"benchmark_holdout=sequences:{pool_path}:100")

    assert spec.pool == frozenset({"PEPTIDE"})
    assert _sequence_pool_mask(["PEPTIDE", "peptlde", "OTHER"], spec.pool, 100).tolist() == [True, True, False]
    empty = tmp_path / "empty.txt"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        parse_holdout_option(f"x=sequences:{empty}:10")


def test_assign_splits_first_match_wins(tmp_path: Path) -> None:
    pool_path = tmp_path / "pool.txt"
    pool_path.write_text("AAAA\nCCCC\n")
    specs = [
        parse_holdout_option("project_holdout=projects:PXD1"),
        parse_holdout_option(f"peptide_holdout=sequences:{pool_path}:100"),
    ]
    table = pa.table(
        {
            "sequence": ["AAAA", "AAAA", "CCCC", "DDDD"],
            "metadata_project_name": ["PXD1", "PXD2", "PXD1", "PXD2"],
        }
    )
    validation = np.array([True, False, False, False])

    assignment = assign_splits(table, specs, validation)

    assert assignment.tolist() == [_VALIDATION, 1, 0, _TRAIN]


def test_main_is_worker_and_chunk_boundary_invariant(tmp_path: Path, fragment_data, monkeypatch) -> None:
    index, _ = fragment_data
    input_root = tmp_path / "input"
    (input_root / "precursor").mkdir(parents=True)
    (input_root / "fragment").mkdir()
    for entry in index:
        _write_arrow(input_root / "fragment" / entry.path.name, ipc.open_stream(entry.path).read_all())
    precursor = pa.table(
        {
            "flat_frag_start_idx": pa.array([0, 4, 8], type=pa.int64()),
            "flat_frag_stop_idx": pa.array([4, 8, 12], type=pa.int64()),
            "metadata_raw_name": ["train", "validation", "train"],
            "sequence": ["TRAINPEP", "VALPEP", "HOLDIDE"],
            "activation": ["HCD", "HCD", "HCD"],
            "pif": [0.9, 0.9, 0.9],
            "sequence_coverage": [0.9, 0.9, 0.9],
        }
    )
    _write_arrow(input_root / "precursor" / "data-00000.arrow", precursor.slice(0, 2))
    _write_arrow(input_root / "precursor" / "data-00001.arrow", precursor.slice(2))
    validation_dir = tmp_path / "validation_hdf"
    validation_dir.mkdir()
    with h5py.File(validation_dir / "validation.hdf", "w") as handle:
        group = handle.create_group("library").create_group("precursor_df")
        group.create_dataset("metadata_raw_name", data=["validation"], dtype=h5py.string_dtype())
    holdout_path = tmp_path / "holdout.txt"
    holdout_path.write_text("HOLDLDE\n")
    monkeypatch.setattr("scripts.preprocessing.filter_annotate_split._PRECURSOR_CHUNK_ROWS", 1)
    outputs = {workers: tmp_path / f"output_{workers}" for workers in (1, 2)}
    for workers, output_root in outputs.items():
        main(
            input_root,
            output_root,
            validation_dir,
            workers=workers,
            rows_per_shard=2,
            exclude_etd=False,
            min_pif=0.0,
            min_sequence_coverage=0.0,
            holdout=[f"benchmark_holdout=sequences:{holdout_path}:100"],
            overwrite=False,
        )

    expected = {
        "train": {"num_examples": 1},
        "validation": {"num_examples": 1},
        "benchmark_holdout": {"num_examples": 1},
        "test": {"num_examples": 0},
    }
    for output_root in outputs.values():
        metadata = json.loads((output_root / "dataset_dict.json").read_text())["splits"]
        assert metadata == expected
    for split in expected:
        assert _read_split(outputs[1], split) == _read_split(outputs[2], split)
        with next((outputs[1] / split).glob("data-*.arrow")).open("rb") as handle:
            assert "flat_frag_start_idx" not in ipc.open_stream(handle).schema.names
