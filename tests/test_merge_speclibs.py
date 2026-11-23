from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from scripts.preprocessing.merge_speclibs import main


def _write_speclib(path: Path, isolation_window: dict[str, float] | None) -> None:
    precursor = pd.DataFrame(
        {
            "charge": [2],
            "precursor_mz_observed": [500.0],
            "rt": [10.0],
            "rt_norm": [0.1],
            "mods": [""],
            "mod_sites": [""],
            "sequence": ["PEPTIDE"],
            "nAA": [7],
            "spec_idx": [0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [1],
        }
    )
    if isolation_window is not None:
        for column, value in isolation_window.items():
            precursor[column] = value

    library = SpecLibFlat()
    library._precursor_df = precursor
    library._fragment_df = pd.DataFrame({"mz": [100.0], "intensity": [1.0]})
    library._protein_df = pd.DataFrame()
    library.save_hdf(str(path))


def test_merge_fills_missing_isolation_window_columns(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy.hdf"
    window_path = tmp_path / "window.hdf"
    partial_path = tmp_path / "partial.hdf"
    output_path = tmp_path / "merged.hdf"
    _write_speclib(legacy_path, None)
    _write_speclib(
        window_path,
        dict(zip(ISOLATION_WINDOW_COLUMNS, (500.1, 0.4, 0.6), strict=True)),
    )
    _write_speclib(
        partial_path,
        {
            "isolation_window_target_mz": 500.1,
            "isolation_window_lower_offset": 0.4,
        },
    )
    main([str(legacy_path), str(window_path), str(partial_path)], str(output_path), 0.0)
    merged = SpecLibFlat()
    merged.load_hdf(str(output_path))
    for column in ISOLATION_WINDOW_COLUMNS:
        values = merged.precursor_df[column].to_numpy()
        assert np.isfinite(values).sum() == 1
        assert np.isnan(values).sum() == 2
    assert merged.precursor_df["spec_idx"].tolist() == [0, 0, 0]
    assert merged.precursor_df["source_file"].tolist() == ["legacy.hdf", "partial.hdf", "window.hdf"]
