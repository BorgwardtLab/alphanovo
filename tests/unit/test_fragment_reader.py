"""Tests for indexed reads across Arrow fragment shards."""

from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import ipc

from alphanovo.utils.fragment_reader import FragmentReader, build_fragment_index


def _write_arrow(path: Path, table: pa.Table) -> None:
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def test_fragment_reader_selects_arbitrary_columns_across_shards(tmp_path: Path) -> None:
    fragment_dir = tmp_path / "fragments"
    fragment_dir.mkdir()
    values = np.arange(12, dtype=np.float32)
    for shard in range(3):
        start = shard * 4
        _write_arrow(
            fragment_dir / f"data-{shard:05d}.arrow",
            pa.table({"b_z1": values[start : start + 4], "y_z2": values[start : start + 4] + 100}),
        )

    index = build_fragment_index(fragment_dir, tmp_path / "index.json", workers=1)
    taken = FragmentReader(index).take(2, 10, ("y_z2", "b_z1"))

    np.testing.assert_array_equal(taken["y_z2"], values[2:10] + 100)
    np.testing.assert_array_equal(taken["b_z1"], values[2:10])
