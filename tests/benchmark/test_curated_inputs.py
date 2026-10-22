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
            "precursor_mz": [500.2],
            "precursor_mz_observed": [500.2],
            "charge": [2.0],
            "charge_observed": [2.0],
            "sequence": [b""],
            "mods": [b""],
            "mod_sites": [b""],
            "nAA": [0],
            "spec_idx": [17],
            "rt": [10.0],
            "rt_norm": [0.1],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [1],
            "isolation_window_target_mz": [500.0],
            "isolation_window_lower_offset": [0.5],
            "isolation_window_upper_offset": [0.75],
        }.items():
            group[name] = values
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = [100.0]
        fragments["intensity"] = [200.0]
    return path


@pytest.mark.parametrize("mode", ["ppm", "window"])
def test_validation_reads_curated_spectra_without_modifying_them(curated_hdf, mode):
    original = curated_hdf.read_bytes()
    result = CliRunner().invoke(app, [str(curated_hdf), "--precursor-match-mode", mode])
    assert result.exit_code == 0, result.exception
    assert curated_hdf.read_bytes() == original
    assert list(curated_hdf.parent.iterdir()) == [curated_hdf]


@pytest.mark.parametrize("field", ["sequence", "mods", "mod_sites", "nAA"])
def test_reference_annotations_cannot_enter_native_inference(curated_hdf, field):
    with h5py.File(curated_hdf, "r+") as handle:
        handle[f"library/precursor_df/{field}"][:] = [1 if field == "nAA" else b"X"]
    with pytest.raises(ValueError, match="reference"):
        validate_hdf(curated_hdf)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("precursor_mz", 999.0, "differs from acquisition"),
        ("charge", 3.0, "differs from acquisition"),
        ("precursor_mz_observed", np.nan, "invalid observed precursor m/z"),
        ("charge_observed", 0.0, "invalid observed precursor charge"),
        ("charge_observed", 2.5, "invalid observed precursor charge"),
        ("isolation_window_target_mz", np.nan, "invalid acquisition isolation windows"),
        ("isolation_window_lower_offset", -1.0, "invalid acquisition isolation windows"),
    ],
)
def test_curated_input_contract_fails_before_inference(curated_hdf, field, value, message):
    with h5py.File(curated_hdf, "r+") as handle:
        handle[f"library/precursor_df/{field}"][:] = [value]
    with pytest.raises(ValueError, match=message):
        validate_hdf(curated_hdf, precursor_match_mode="window")


def test_window_metadata_is_required_only_for_window_decoding(curated_hdf):
    with h5py.File(curated_hdf, "r+") as handle:
        del handle["library/precursor_df/isolation_window_target_mz"]
    validate_hdf(curated_hdf, precursor_match_mode="ppm")
    with pytest.raises(ValueError, match="missing acquisition isolation-window fields"):
        validate_hdf(curated_hdf, precursor_match_mode="window")
