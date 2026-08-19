"""Tests for capping PSMs per (sequence + mods + charge) group."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from pyarrow import ipc

import scripts.preprocessing.cap_psm_per_group as cap_script

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "preprocessing" / "cap_psm_per_group.py"

CAP_SCHEMA = pa.schema(
    [
        pa.field("mod_seq_charge_hash", pa.uint64()),
        pa.field("score", pa.float64()),
        pa.field("activation", pa.string()),
        pa.field("sequence", pa.string()),
        pa.field("mzs", pa.list_(pa.float32())),
        pa.field("intensities", pa.list_(pa.float32())),
    ]
)

ISOLATION_WINDOW_SCHEMA = pa.schema(
    [
        *CAP_SCHEMA,
        pa.field("isolation_window_target_mz", pa.float64()),
        pa.field("isolation_window_lower_offset", pa.float64()),
        pa.field("isolation_window_upper_offset", pa.float64()),
    ]
)

GROUP_TOP_K = 12345
GROUP_SPANS_SHARDS = 7777
GROUP_TIED_SCORES = 99999
GROUP_UNDER_CAP = 1
GROUP_SINGLE_ROW = 2
GROUP_UNIFORM_ACTIVATION = 55
GROUP_TWO_ACTIVATIONS = 42
GROUP_THREE_ACTIVATIONS = 77
GROUP_MIXED_ACTIVATION = 100
GROUP_HCD_ONLY = 200

VALIDATION_ROW_COUNT = 2


def _psm(group: int, score: float, *, activation: str = "HCD", sequence: str = "PEPTIDE") -> dict[str, Any]:
    return {
        "mod_seq_charge_hash": group,
        "score": score,
        "activation": activation,
        "sequence": sequence,
        "mzs": [100.0],
        "intensities": [1.0],
    }


TRAIN_SHARD_0: list[dict[str, Any]] = [
    _psm(GROUP_TOP_K, 0.5),
    _psm(GROUP_TOP_K, 0.9),
    _psm(GROUP_TOP_K, 0.3),
    _psm(GROUP_TOP_K, 0.7),
    _psm(GROUP_SPANS_SHARDS, 0.1),
    _psm(GROUP_SPANS_SHARDS, 0.9),
    _psm(GROUP_TIED_SCORES, 0.5, sequence="FIRST"),
    _psm(GROUP_TIED_SCORES, 0.5, sequence="SECOND"),
    _psm(GROUP_UNDER_CAP, 0.8),
    _psm(GROUP_UNDER_CAP, 0.6),
    _psm(GROUP_SINGLE_ROW, 0.9),
    _psm(GROUP_UNIFORM_ACTIVATION, 0.9),
    _psm(GROUP_UNIFORM_ACTIVATION, 0.8),
    _psm(GROUP_UNIFORM_ACTIVATION, 0.7),
    *(_psm(GROUP_TWO_ACTIVATIONS, 0.9 - i * 0.05) for i in range(5)),
    *(_psm(GROUP_THREE_ACTIVATIONS, 0.95 - i * 0.05) for i in range(3)),
    _psm(GROUP_MIXED_ACTIVATION, 0.9),
    _psm(GROUP_MIXED_ACTIVATION, 0.8),
    _psm(GROUP_HCD_ONLY, 0.95),
]

TRAIN_SHARD_1: list[dict[str, Any]] = [
    _psm(GROUP_SPANS_SHARDS, 0.5),
    _psm(GROUP_SPANS_SHARDS, 0.8),
    _psm(GROUP_TIED_SCORES, 0.5, sequence="THIRD"),
    _psm(GROUP_UNIFORM_ACTIVATION, 0.6),
    _psm(GROUP_UNIFORM_ACTIVATION, 0.5),
    *(_psm(GROUP_TWO_ACTIVATIONS, 0.9 - i * 0.05) for i in range(5, 10)),
    _psm(GROUP_TWO_ACTIVATIONS, 0.80, activation="CID"),
    _psm(GROUP_TWO_ACTIVATIONS, 0.70, activation="CID"),
    *(_psm(GROUP_THREE_ACTIVATIONS, 0.95 - i * 0.05) for i in range(3, 5)),
    *(_psm(GROUP_THREE_ACTIVATIONS, 0.80 - i * 0.05, activation="CID") for i in range(2)),
    _psm(GROUP_THREE_ACTIVATIONS, 0.60, activation="Any"),
    _psm(GROUP_MIXED_ACTIVATION, 0.7),
    _psm(GROUP_MIXED_ACTIVATION, 0.85, activation="CID"),
    _psm(GROUP_HCD_ONLY, 0.6),
]

VALIDATION_ROWS: list[dict[str, Any]] = [
    _psm(900, 0.95, sequence="VAL"),
    _psm(901, 0.85, sequence="VAL2"),
]


def _rows_to_columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {key: [row[key] for row in rows] for key in rows[0]}


def _write_arrow_shard(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pydict(_rows_to_columns(rows), schema=schema)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _write_empty_arrow_shard(path: Path, schema: pa.Schema) -> None:
    table = pa.Table.from_pydict({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)
    with path.open("wb") as handle, ipc.new_stream(handle, schema) as writer:
        writer.write_table(table)


def _read_shard_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        return ipc.open_stream(handle).read_all().to_pylist()


def _read_split_rows(root: Path, split_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / split_name).glob("*.arrow")):
        rows.extend(_read_shard_rows(path))
    return rows


def _rows_in_group(rows: list[dict[str, Any]], group: int) -> list[dict[str, Any]]:
    return [row for row in rows if row["mod_seq_charge_hash"] == group]


def _kept_scores(rows: list[dict[str, Any]], group: int) -> list[float]:
    return sorted((row["score"] for row in _rows_in_group(rows, group)), reverse=True)


def _activation_counts(rows: list[dict[str, Any]], group: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _rows_in_group(rows, group):
        counts[row["activation"]] = counts.get(row["activation"], 0) + 1
    return counts


def _build_source_dataset(
    root: Path,
    train_shards: list[list[dict[str, Any]]],
    schema: pa.Schema,
    validation_rows: list[dict[str, Any]],
) -> Path:
    """Write a source dataset with the given train shards, validation rows, and an empty test split."""
    train_dir = root / "train"
    train_dir.mkdir(parents=True)
    for shard_idx, chunk in enumerate(train_shards):
        _write_arrow_shard(train_dir / f"data-{shard_idx:05d}-of-{len(train_shards):05d}.arrow", chunk, schema)

    val_dir = root / "validation"
    val_dir.mkdir(parents=True)
    val_shard = val_dir / "data-00000-of-00001.arrow"
    if validation_rows:
        _write_arrow_shard(val_shard, validation_rows, schema)
    else:
        _write_empty_arrow_shard(val_shard, schema)

    test_dir = root / "test"
    test_dir.mkdir(parents=True)
    _write_empty_arrow_shard(test_dir / "data-00000-of-00001.arrow", schema)

    dataset_dict = {
        "splits": {
            "train": {"num_examples": sum(len(chunk) for chunk in train_shards)},
            "validation": {"num_examples": len(validation_rows)},
            "test": {"num_examples": 0},
        }
    }
    (root / "dataset_dict.json").write_text(json.dumps(dataset_dict))

    return root


@pytest.fixture(scope="session")
def cap_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two-shard source dataset covering every capping scenario, shared by the whole module.

    ``cap_psm_per_group`` only reads ``input_dir`` (outputs go to a per-test
    ``output_dir``, with ``validation``/``test`` symlinked back in), and the keep mask
    is computed independently per ``mod_seq_charge_hash``, so one corpus of disjoint
    groups serves every test without cross-talk.
    """
    root = tmp_path_factory.mktemp("cap_source")
    return _build_source_dataset(root, [TRAIN_SHARD_0, TRAIN_SHARD_1], CAP_SCHEMA, VALIDATION_ROWS)


@pytest.fixture(scope="session")
def cap_source_incomplete_windows(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Source dataset whose only train row carries a NaN isolation-window lower offset."""
    rows = [
        {
            **_psm(GROUP_TOP_K, 0.9),
            "isolation_window_target_mz": 500.1,
            "isolation_window_lower_offset": float("nan"),
            "isolation_window_upper_offset": 0.6,
        }
    ]
    root = tmp_path_factory.mktemp("cap_source_incomplete_windows")
    return _build_source_dataset(root, [rows], ISOLATION_WINDOW_SCHEMA, [])


@pytest.fixture(autouse=True)
def _keep_session_log_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop the script's ``configure_logging`` from tearing down the test session's loguru sinks.

    Running the script in-process would otherwise call ``logger.remove()`` and rebind
    loguru to a captured stream that dies with the test, silencing ``caplog`` here and
    in every later test.
    """
    monkeypatch.setattr(cap_script, "configure_logging", lambda *args, **kwargs: None)


def _cap(source: Path, output: Path, max_psms: int) -> None:
    cap_script.cap_psm_per_group(
        input_dir=source,
        output_dir=output,
        max_psms_per_group=max_psms,
        overwrite=True,
        workers=1,
    )


def test_cap_warns_on_incomplete_isolation_windows(
    tmp_path: Path,
    cap_source_incomplete_windows: Path,
    caplog,
) -> None:
    """Capping warns and still writes output when isolation windows are incomplete."""
    output = tmp_path / "capped_bad_output"
    _cap(cap_source_incomplete_windows, output, max_psms=20)

    assert "missing or invalid isolation window" in caplog.text
    assert list(output.rglob("*.arrow"))


def test_basic_capping(tmp_path: Path, cap_source: Path) -> None:
    """Group of 4 PSMs with K=2: only top-2 by score survive."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert len(_rows_in_group(rows, GROUP_TOP_K)) == 2
    assert _kept_scores(rows, GROUP_TOP_K) == [0.9, 0.7]


def test_no_capping_needed(tmp_path: Path, cap_source: Path) -> None:
    """Groups already at or below K pass through unchanged."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=5)

    rows = _read_split_rows(output, "train")
    assert _kept_scores(rows, GROUP_UNDER_CAP) == [0.8, 0.6]
    assert _kept_scores(rows, GROUP_SINGLE_ROW) == [0.9]


def test_tiebreaking(tmp_path: Path, cap_source: Path) -> None:
    """3 PSMs with same score, K=2: first two by dataset order kept."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert [row["sequence"] for row in _rows_in_group(rows, GROUP_TIED_SCORES)] == ["FIRST", "SECOND"]


def test_validation_symlinked(tmp_path: Path, cap_source: Path) -> None:
    """Verify validation/ is symlinked to source."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=20)

    val_link = output / "validation"
    assert val_link.is_symlink()
    assert val_link.resolve() == (cap_source / "validation").resolve()

    test_link = output / "test"
    assert test_link.is_symlink()
    assert test_link.resolve() == (cap_source / "test").resolve()


def test_metadata_correct(tmp_path: Path, cap_source: Path) -> None:
    """Verify dataset_dict.json counts match the written train split and the source's other splits."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=2)

    train_rows = _read_split_rows(output, "train")
    assert train_rows
    dataset_dict = json.loads((output / "dataset_dict.json").read_text())
    assert dataset_dict["splits"]["train"]["num_examples"] == len(train_rows)
    assert dataset_dict["splits"]["validation"]["num_examples"] == VALIDATION_ROW_COUNT
    assert dataset_dict["splits"]["test"]["num_examples"] == 0


def test_multi_shard_capping(tmp_path: Path, cap_source: Path) -> None:
    """Rows spanning multiple shards are correctly capped."""
    input_shards = sorted((cap_source / "train").glob("*.arrow"))
    assert len(input_shards) > 1
    assert all(_rows_in_group(_read_shard_rows(path), GROUP_SPANS_SHARDS) for path in input_shards)

    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert len(_rows_in_group(rows, GROUP_SPANS_SHARDS)) == 2
    assert _kept_scores(rows, GROUP_SPANS_SHARDS) == [0.9, 0.8]


def test_round_robin_activation_capping(tmp_path: Path, cap_source: Path) -> None:
    """10 HCD + 2 CID, K=4: round-robin keeps 2 HCD + 2 CID."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=4)

    rows = _read_split_rows(output, "train")
    assert len(_rows_in_group(rows, GROUP_TWO_ACTIVATIONS)) == 4
    assert _activation_counts(rows, GROUP_TWO_ACTIVATIONS) == {"HCD": 2, "CID": 2}


def test_single_activation_matches_topk(tmp_path: Path, cap_source: Path) -> None:
    """All same activation: round-robin degenerates to top-K by score."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=3)

    rows = _read_split_rows(output, "train")
    assert len(_rows_in_group(rows, GROUP_UNIFORM_ACTIVATION)) == 3
    assert _kept_scores(rows, GROUP_UNIFORM_ACTIVATION) == [0.9, 0.8, 0.7]


def test_round_robin_three_activations(tmp_path: Path, cap_source: Path) -> None:
    """HCD(5) + CID(2) + Any(1), K=5: keeps 2 HCD + 2 CID + 1 Any."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=5)

    rows = _read_split_rows(output, "train")
    assert len(_rows_in_group(rows, GROUP_THREE_ACTIVATIONS)) == 5
    assert _activation_counts(rows, GROUP_THREE_ACTIVATIONS) == {"HCD": 2, "CID": 2, "Any": 1}


def test_round_robin_multi_group(tmp_path: Path, cap_source: Path) -> None:
    """Two groups with different activation distributions."""
    output = tmp_path / "capped_output"
    _cap(cap_source, output, max_psms=2)

    rows = _read_split_rows(output, "train")
    assert _activation_counts(rows, GROUP_MIXED_ACTIVATION) == {"HCD": 1, "CID": 1}
    assert _activation_counts(rows, GROUP_HCD_ONLY) == {"HCD": 2}


def test_cap_workers(tmp_path: Path, cap_source: Path) -> None:
    """``--workers 2`` produces the same top-K result as single-process, pinning the CLI argv contract.

    This is the module's only subprocess test: the multiprocessing fan-out forks, and
    forking the multi-threaded pytest process is what the script's own CLI avoids.
    """
    output = tmp_path / "capped_output"
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--input",
        str(cap_source),
        "--output",
        str(output),
        "--max-psms-per-group",
        "2",
        "--overwrite",
        "--workers",
        "2",
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603

    rows = _read_split_rows(output, "train")
    assert len(_rows_in_group(rows, GROUP_SPANS_SHARDS)) == 2
    assert _kept_scores(rows, GROUP_SPANS_SHARDS) == [0.9, 0.8]
    assert _kept_scores(rows, GROUP_TOP_K) == [0.9, 0.7]
