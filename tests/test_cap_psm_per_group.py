"""Tests for capping PSMs per (sequence + mods + charge) group."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "preprocessing" / "cap_psm_per_group.py"


def _rows_to_columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {key: [row[key] for row in rows] for key in rows[0]}


def _write_arrow_shard(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pydict(_rows_to_columns(rows), schema=schema)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _read_split_rows(root: Path, split_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / split_name).glob("*.arrow")):
        with path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            rows.extend(reader.read_all().to_pylist())
    return rows


@pytest.fixture
def cap_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("mod_seq_charge_hash", pa.uint64()),
            pa.field("score", pa.float64()),
            pa.field("activation", pa.string()),
            pa.field("sequence", pa.string()),
            pa.field("mzs", pa.list_(pa.float32())),
            pa.field("intensities", pa.list_(pa.float32())),
        ]
    )


def _build_source_dataset(
    tmp_path: Path,
    train_rows: list[dict[str, Any]],
    schema: pa.Schema,
    *,
    shards: int = 1,
    validation_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Build a minimal source dataset directory with train (and optional validation/test)."""
    root = tmp_path / "source_dataset"
    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    rows_per_shard = max(1, len(train_rows) // shards)
    for shard_idx in range(shards):
        start = shard_idx * rows_per_shard
        end = len(train_rows) if shard_idx == shards - 1 else start + rows_per_shard
        chunk = train_rows[start:end]
        if not chunk:
            continue
        shard_path = train_dir / f"data-{shard_idx:05d}-of-{shards:05d}.arrow"
        _write_arrow_shard(shard_path, chunk, schema)

    val_dir = root / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    if validation_rows:
        _write_arrow_shard(val_dir / "data-00000-of-00001.arrow", validation_rows, schema)
    else:
        table = pa.Table.from_pydict({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)
        with (val_dir / "data-00000-of-00001.arrow").open("wb") as handle, ipc.new_stream(handle, schema) as writer:
            writer.write_table(table)

    test_dir = root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pydict({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)
    with (test_dir / "data-00000-of-00001.arrow").open("wb") as handle, ipc.new_stream(handle, schema) as writer:
        writer.write_table(table)

    num_val = len(validation_rows) if validation_rows else 0
    dataset_dict = {
        "splits": {
            "train": {"num_examples": len(train_rows)},
            "validation": {"num_examples": num_val},
            "test": {"num_examples": 0},
        }
    }
    (root / "dataset_dict.json").write_text(json.dumps(dataset_dict))

    return root


def _run_cap_script(
    source: Path,
    output: Path,
    max_psms: int,
    *,
    workers: int = 1,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(source),
        "--output",
        str(output),
        "--max-psms-per-group",
        str(max_psms),
        "--overwrite",
        "--workers",
        str(workers),
    ]
    return subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603


def test_cap_rejects_incomplete_isolation_windows(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Capping fails before writing a fresh dataset with missing isolation windows."""
    schema = pa.schema(
        [
            *cap_schema,
            pa.field("isolation_window_target_mz", pa.float64()),
            pa.field("isolation_window_lower_offset", pa.float64()),
            pa.field("isolation_window_upper_offset", pa.float64()),
        ]
    )
    train_rows = [
        {
            "mod_seq_charge_hash": np.uint64(1),
            "score": 0.9,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [100.0],
            "intensities": [1.0],
            "isolation_window_target_mz": 500.1,
            "isolation_window_lower_offset": float("nan"),
            "isolation_window_upper_offset": 0.6,
        }
    ]
    source = _build_source_dataset(tmp_path, train_rows, schema)
    output = tmp_path / "capped_bad_output"

    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--input",
            str(source),
            "--output",
            str(output),
            "--max-psms-per-group",
            "20",
            "--overwrite",
            "--workers",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "missing or partial isolation window" in result.stderr


def test_basic_capping(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Group of 4 PSMs with K=2: only top-2 by score survive."""
    h = np.uint64(12345)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.9,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.3,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [102.0],
            "intensities": [1.2],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.7,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [103.0],
            "intensities": [1.3],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 2
    kept_scores = sorted([r["score"] for r in rows], reverse=True)
    assert kept_scores == [0.9, 0.7]


def test_no_capping_needed(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """All groups <= K: output equals input."""
    train_rows = [
        {
            "mod_seq_charge_hash": np.uint64(1),
            "score": 0.8,
            "activation": "HCD",
            "sequence": "AAA",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": np.uint64(1),
            "score": 0.6,
            "activation": "HCD",
            "sequence": "AAA",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": np.uint64(2),
            "score": 0.9,
            "activation": "HCD",
            "sequence": "BBB",
            "mzs": [102.0],
            "intensities": [1.2],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=5)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 3


def test_tiebreaking(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """3 PSMs with same score, K=2: first two by dataset order kept."""
    h = np.uint64(99999)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "FIRST",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "SECOND",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "THIRD",
            "mzs": [102.0],
            "intensities": [1.2],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 2
    kept_sequences = [r["sequence"] for r in rows]
    assert kept_sequences == ["FIRST", "SECOND"]


def test_validation_symlinked(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Verify validation/ is symlinked to source."""
    train_rows = [
        {
            "mod_seq_charge_hash": np.uint64(1),
            "score": 0.8,
            "activation": "HCD",
            "sequence": "AAA",
            "mzs": [100.0],
            "intensities": [1.0],
        },
    ]
    val_rows = [
        {
            "mod_seq_charge_hash": np.uint64(2),
            "score": 0.9,
            "activation": "HCD",
            "sequence": "BBB",
            "mzs": [102.0],
            "intensities": [1.2],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema, validation_rows=val_rows)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=20)

    val_link = output / "validation"
    assert val_link.is_symlink()
    assert val_link.resolve() == (source / "validation").resolve()

    test_link = output / "test"
    assert test_link.is_symlink()
    assert test_link.resolve() == (source / "test").resolve()


def test_metadata_correct(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Verify dataset_dict.json has correct counts after capping."""
    h = np.uint64(42)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.9,
            "activation": "HCD",
            "sequence": "PEP",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.8,
            "activation": "HCD",
            "sequence": "PEP",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.7,
            "activation": "HCD",
            "sequence": "PEP",
            "mzs": [102.0],
            "intensities": [1.2],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.6,
            "activation": "HCD",
            "sequence": "PEP",
            "mzs": [103.0],
            "intensities": [1.3],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "PEP",
            "mzs": [104.0],
            "intensities": [1.4],
        },
    ]
    val_rows = [
        {
            "mod_seq_charge_hash": np.uint64(99),
            "score": 0.95,
            "activation": "HCD",
            "sequence": "VAL",
            "mzs": [200.0],
            "intensities": [2.0],
        },
        {
            "mod_seq_charge_hash": np.uint64(100),
            "score": 0.85,
            "activation": "HCD",
            "sequence": "VAL2",
            "mzs": [201.0],
            "intensities": [2.1],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema, validation_rows=val_rows)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=2)

    dataset_dict = json.loads((output / "dataset_dict.json").read_text())
    assert dataset_dict["splits"]["train"]["num_examples"] == 2
    assert dataset_dict["splits"]["validation"]["num_examples"] == 2
    assert dataset_dict["splits"]["test"]["num_examples"] == 0


def test_multi_shard_capping(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Rows spanning multiple shards are correctly capped."""
    h = np.uint64(7777)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.1,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.9,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [102.0],
            "intensities": [1.2],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.8,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [103.0],
            "intensities": [1.3],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema, shards=2)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 2
    kept_scores = sorted([r["score"] for r in rows], reverse=True)
    assert kept_scores == [0.9, 0.8]


def test_round_robin_activation_capping(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """10 HCD + 2 CID, K=4: round-robin keeps 2 HCD + 2 CID."""
    h = np.uint64(42)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.9 - i * 0.05,
            "activation": "HCD",
            "sequence": "PEP",
            "mzs": [100.0],
            "intensities": [1.0],
        }
        for i in range(10)
    ]
    train_rows.append(
        {
            "mod_seq_charge_hash": h,
            "score": 0.80,
            "activation": "CID",
            "sequence": "PEP",
            "mzs": [101.0],
            "intensities": [1.1],
        }
    )
    train_rows.append(
        {
            "mod_seq_charge_hash": h,
            "score": 0.70,
            "activation": "CID",
            "sequence": "PEP",
            "mzs": [102.0],
            "intensities": [1.2],
        }
    )

    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"
    _run_cap_script(source, output, max_psms=4)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 4
    activation_counts: dict[str, int] = {}
    for r in rows:
        act = r["activation"]
        activation_counts[act] = activation_counts.get(act, 0) + 1
    assert activation_counts["HCD"] == 2
    assert activation_counts["CID"] == 2


def test_single_activation_matches_topk(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """All same activation: round-robin degenerates to top-K by score."""
    h = np.uint64(55)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.9,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.8,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.7,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [102.0],
            "intensities": [1.2],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.6,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [103.0],
            "intensities": [1.3],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [104.0],
            "intensities": [1.4],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"
    _run_cap_script(source, output, max_psms=3)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 3
    kept_scores = sorted([r["score"] for r in rows], reverse=True)
    assert kept_scores == [0.9, 0.8, 0.7]


def test_round_robin_three_activations(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """HCD(5) + CID(2) + Any(1), K=5: keeps 2 HCD + 2 CID + 1 Any."""
    h = np.uint64(77)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.95 - i * 0.05,
            "activation": "HCD",
            "sequence": "X",
            "mzs": [100.0],
            "intensities": [1.0],
        }
        for i in range(5)
    ]
    train_rows.extend(
        {
            "mod_seq_charge_hash": h,
            "score": 0.80 - i * 0.05,
            "activation": "CID",
            "sequence": "X",
            "mzs": [101.0],
            "intensities": [1.1],
        }
        for i in range(2)
    )
    train_rows.append(
        {
            "mod_seq_charge_hash": h,
            "score": 0.60,
            "activation": "Any",
            "sequence": "X",
            "mzs": [102.0],
            "intensities": [1.2],
        }
    )

    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"
    _run_cap_script(source, output, max_psms=5)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 5
    activation_counts: dict[str, int] = {}
    for r in rows:
        act = r["activation"]
        activation_counts[act] = activation_counts.get(act, 0) + 1
    assert activation_counts["HCD"] == 2
    assert activation_counts["CID"] == 2
    assert activation_counts["Any"] == 1


def test_round_robin_multi_group(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Two groups with different activation distributions."""
    h1 = np.uint64(100)
    h2 = np.uint64(200)
    train_rows = [
        {
            "mod_seq_charge_hash": h1,
            "score": 0.9,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h1,
            "score": 0.8,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h1,
            "score": 0.7,
            "activation": "HCD",
            "sequence": "A",
            "mzs": [102.0],
            "intensities": [1.2],
        },
        {
            "mod_seq_charge_hash": h1,
            "score": 0.85,
            "activation": "CID",
            "sequence": "A",
            "mzs": [103.0],
            "intensities": [1.3],
        },
        {
            "mod_seq_charge_hash": h2,
            "score": 0.95,
            "activation": "HCD",
            "sequence": "B",
            "mzs": [104.0],
            "intensities": [1.4],
        },
        {
            "mod_seq_charge_hash": h2,
            "score": 0.6,
            "activation": "HCD",
            "sequence": "B",
            "mzs": [105.0],
            "intensities": [1.5],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema)
    output = tmp_path / "capped_output"
    _run_cap_script(source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 4

    g1_rows = [r for r in rows if r["mod_seq_charge_hash"] == h1]
    g1_acts = sorted([r["activation"] for r in g1_rows])
    assert g1_acts == ["CID", "HCD"]

    g2_rows = [r for r in rows if r["mod_seq_charge_hash"] == h2]
    assert len(g2_rows) == 2
    assert all(r["activation"] == "HCD" for r in g2_rows)


def test_cap_workers(tmp_path: Path, cap_schema: pa.Schema) -> None:
    """Verify that --workers 2 produces the same results as single-process."""
    h = np.uint64(12345)
    train_rows = [
        {
            "mod_seq_charge_hash": h,
            "score": 0.5,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [100.0],
            "intensities": [1.0],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.9,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [101.0],
            "intensities": [1.1],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.3,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [102.0],
            "intensities": [1.2],
        },
        {
            "mod_seq_charge_hash": h,
            "score": 0.7,
            "activation": "HCD",
            "sequence": "PEPTIDE",
            "mzs": [103.0],
            "intensities": [1.3],
        },
    ]
    source = _build_source_dataset(tmp_path, train_rows, cap_schema, shards=2)
    output = tmp_path / "capped_output"

    _run_cap_script(source, output, max_psms=2, workers=2)

    rows = _read_split_rows(output, "train")
    assert len(rows) == 2
    kept_scores = sorted([r["score"] for r in rows], reverse=True)
    assert kept_scores == [0.9, 0.7]
