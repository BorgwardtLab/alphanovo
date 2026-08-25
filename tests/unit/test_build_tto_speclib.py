"""Tests for the TTO spectral-library builder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from alphabase.spectral_library.base import SpecLibBase
from pyarrow import ipc

from alphanovo.utils.fragment_reader import build_fragment_index
from scripts.preprocessing.peptdeep.build_tto_speclib import _gather_dense, main


def _write_arrow(path: Path, table: pa.Table) -> None:
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def test_gather_dense_preserves_range_and_column_order_across_shards(tmp_path: Path) -> None:
    fragment_dir = tmp_path / "fragment_intensity"
    fragment_dir.mkdir()
    values = np.arange(12, dtype=np.float32)
    for shard in range(3):
        start = shard * 4
        _write_arrow(
            fragment_dir / f"data-{shard:05d}.arrow",
            pa.table({"b_z1": values[start : start + 4], "y_z2": values[start : start + 4] + 100}),
        )
    index = build_fragment_index(fragment_dir, tmp_path / "index.json", workers=1)
    frame = pd.DataFrame({"frag_start_idx": [2, 8], "frag_stop_idx": [6, 11]})

    gathered = _gather_dense(frame, index, ["y_z2", "b_z1"])

    expected_rows = np.concatenate((np.arange(2, 6), np.arange(8, 11))).astype(np.float32)
    np.testing.assert_array_equal(gathered[:, 0], expected_rows + 100)
    np.testing.assert_array_equal(gathered[:, 1], expected_rows)
    assert gathered.dtype == np.float32


def test_main_builds_loadable_speclib_with_parallel_readers(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    precursor_dir = input_root / "precursor"
    intensity_dir = input_root / "fragment_intensity"
    mz_dir = input_root / "fragment_mz"
    precursor_dir.mkdir(parents=True)
    intensity_dir.mkdir()
    mz_dir.mkdir()

    precursor = pa.table(
        {
            "sequence": ["PEPT", "AAA"],
            "mods": ["", ""],
            "mod_sites": ["", ""],
            "charge": pa.array([2, 2], type=pa.int8()),
            "nAA": pa.array([4, 3], type=pa.int16()),
            "rt": pa.array([10.0, 20.0], type=pa.float32()),
            "rt_norm": pa.array([0.25, 0.5], type=pa.float32()),
            "nce": pa.array([30.0, 30.0], type=pa.float32()),
            "precursor_mz": pa.array([400.0, 300.0], type=pa.float32()),
            "activation": ["HCD", "HCD"],
            "metadata_project_name": ["project", "project"],
            "metadata_partition_name": ["partition", "partition"],
            "metadata_raw_name": ["raw-a", "raw-b"],
            "frag_start_idx": pa.array([1, 4], type=pa.int64()),
            "frag_stop_idx": pa.array([4, 6], type=pa.int64()),
        }
    )
    _write_arrow(precursor_dir / "data-00000.arrow", precursor.slice(0, 1))
    _write_arrow(precursor_dir / "data-00001.arrow", precursor.slice(1, 1))

    intensity = np.arange(6, dtype=np.float32)
    mz = np.arange(6, dtype=np.float32) + 100
    for shard, fragment_slice in enumerate((slice(0, 3), slice(3, 6))):
        _write_arrow(
            intensity_dir / f"data-{shard:05d}.arrow",
            pa.table({"b_z1": intensity[fragment_slice], "y_z1": intensity[fragment_slice] + 10}),
        )
        _write_arrow(
            mz_dir / f"data-{shard:05d}.arrow",
            pa.table({"b_z1": mz[fragment_slice], "y_z1": mz[fragment_slice] + 10}),
        )

    output = tmp_path / "tto.hdf"
    main(input_root, output, samples_per_raw=1, workers=2, seed=7, index_cache=None)

    library = SpecLibBase()
    library.load_hdf(str(output))
    assert len(library.precursor_df) == 2
    assert library.charged_frag_types == ["b_z1", "y_z1"]
    np.testing.assert_array_equal(library.fragment_intensity_df["b_z1"], intensity[1:])
    np.testing.assert_array_equal(library.fragment_mz_df["y_z1"], mz[1:] + 10)
