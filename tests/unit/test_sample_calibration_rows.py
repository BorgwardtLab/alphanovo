"""Tests for calibration-row sampling."""

import json
from pathlib import Path

import pyarrow as pa
from pyarrow import ipc

from scripts.preprocessing.sample_calibration_rows import main


def _write_arrow(path: Path, table: pa.Table) -> None:
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def test_main_is_deterministic_with_parallel_workers(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for shard in range(2):
        rows = 10
        table = pa.table(
            {
                "sequence": [f"PEPTIDE{index}A" for index in range(rows)],
                "mods": [""] * rows,
                "mod_sites": [""] * rows,
                "charge": pa.array([2] * rows, type=pa.int8()),
                "nAA": pa.array([8] * rows, type=pa.int16()),
                "metadata_project_name": ["project"] * rows,
                "metadata_partition_name": ["partition"] * rows,
                "metadata_raw_name": [f"raw-{shard}"] * rows,
            }
        )
        _write_arrow(train_dir / f"data-{shard:05d}.arrow", table)

    outputs = [tmp_path / "output-a", tmp_path / "output-b"]
    for output in outputs:
        main(train_dir, output, samples=6, workers=2, seed=17)

    rows_a = json.loads((outputs[0] / "sampled_rows.json").read_text())
    rows_b = json.loads((outputs[1] / "sampled_rows.json").read_text())
    assert rows_a == rows_b
    assert len(rows_a) == 6
