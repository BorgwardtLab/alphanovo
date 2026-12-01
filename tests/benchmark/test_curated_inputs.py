from pathlib import Path

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from experiments.benchmark.curated_inputs import app, validate_hdf


@pytest.fixture
def curated_hdf(tmp_path: Path) -> Path:
    path = tmp_path / "native.hdf"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "source_file": ["a.raw", "a.raw", "b.raw"],
            "source_spectrum_id": ["0007", "opaque=8,a", "0007"],
            "precursor_mz": [500.2, 600.3, 700.4],
            "precursor_mz_observed": [500.2, 600.3, 700.4],
            "charge": [2.0, 0.0, 3.0],
            "charge_observed": [2.0, 0.0, 3.0],
            "sequence": ["PEPTIDE", "ACDEF", "HIKLM"],
            "mods": ["", "", ""],
            "mod_sites": ["", "", ""],
            "nAA": [7, 5, 5],
            "rt": [10.0, 20.0, 30.0],
            "rt_norm": [0.1, 0.2, 0.3],
            "flat_frag_start_idx": [0, 1, 3],
            "flat_frag_stop_idx": [1, 3, 4],
            "isolation_window_target_mz": [500.0, np.nan, 700.0],
            "isolation_window_lower_offset": [0.5, np.nan, 0.5],
            "isolation_window_upper_offset": [0.75, np.nan, 0.75],
        }.items():
            if isinstance(values[0], str):
                group.create_dataset(name, data=values, dtype=h5py.string_dtype())
            else:
                group[name] = values
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = [100.0, 150.0, 175.0, 200.0]
        fragments["intensity"] = [200.0, 150.0, 175.0, 100.0]
    return path


@pytest.mark.parametrize("mode", ["ppm", "window"])
@pytest.mark.parametrize(("charge_observed", "charge"), [(0.0, 0.0), (0.0, np.nan), (np.nan, np.nan)])
def test_validation_preserves_labeled_unknown_charge_spectra(curated_hdf, mode, charge_observed, charge):
    with h5py.File(curated_hdf, "r+") as handle:
        handle["library/precursor_df/charge_observed"][1] = charge_observed
        handle["library/precursor_df/charge"][1] = charge
    original = curated_hdf.read_bytes()
    result = CliRunner().invoke(app, [str(curated_hdf), "--precursor-match-mode", mode])
    assert result.exit_code == 0, result.exception
    assert curated_hdf.read_bytes() == original


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sequence", "", "a.raw/0007: a nonempty reference label is required"),
        ("mods", "Phospho@S", "a.raw/0007: Modification names and sites must both be supplied"),
        ("precursor_mz", 999.0, "differs from acquisition"),
        ("charge", 3.0, "differs from acquisition"),
        ("precursor_mz_observed", np.nan, "invalid observed precursor m/z"),
        ("charge_observed", -1.0, "invalid observed precursor charge"),
        ("charge_observed", np.inf, "invalid observed precursor charge"),
        ("charge", np.nan, "differs from acquisition"),
        ("charge_observed", 2.5, "invalid observed precursor charge"),
        ("isolation_window_target_mz", np.nan, "invalid acquisition isolation windows"),
        ("isolation_window_lower_offset", -1.0, "invalid acquisition isolation windows"),
        ("flat_frag_stop_idx", 99, "fragment indices"),
    ],
)
def test_curated_input_contract_fails_before_inference(curated_hdf, field, value, message):
    with h5py.File(curated_hdf, "r+") as handle:
        handle[f"library/precursor_df/{field}"][0] = value
    with pytest.raises(ValueError, match=message):
        validate_hdf(curated_hdf, precursor_match_mode="window")


def test_window_metadata_is_required_only_for_window_decoding(curated_hdf):
    with h5py.File(curated_hdf, "r+") as handle:
        del handle["library/precursor_df/isolation_window_target_mz"]
    validate_hdf(curated_hdf, precursor_match_mode="ppm")
    with pytest.raises(ValueError, match="missing acquisition isolation-window fields"):
        validate_hdf(curated_hdf, precursor_match_mode="window")
