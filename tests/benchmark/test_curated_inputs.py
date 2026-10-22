from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from experiments.benchmark.curated_inputs import app, validate_hdf, validate_reference_pair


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


@pytest.fixture
def reference_pair(tmp_path):
    reference = tmp_path / "reference.hdf"
    native = tmp_path / "native.hdf"
    with h5py.File(reference, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "spec_idx": [17, 21, 30],
            "precursor_mz_observed": [500.2, 600.3, 700.4],
            "charge_observed": [2, 0, 3],
            "charge": [2, 0, 3],
            "rt": [10.0, 20.0, 30.0],
            "rt_norm": [0.1, 0.2, 0.3],
            "flat_frag_start_idx": [0, 1, 3],
            "flat_frag_stop_idx": [1, 3, 4],
            "sequence": [b"PEPTIDE", b"ACDEF", b"HIKLM"],
        }.items():
            group[name] = values
    with h5py.File(native, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "spec_idx": [0, 1],
            "precursor_mz": [500.2, 700.4],
            "precursor_mz_observed": [500.2, 700.4],
            "charge": [2, 3],
            "charge_observed": [2, 3],
            "rt": [10.0, 30.0],
            "rt_norm": [0.1, 0.3],
            "flat_frag_start_idx": [0, 1],
            "flat_frag_stop_idx": [1, 2],
            "sequence": [b"", b""],
            "mods": [b"", b""],
            "mod_sites": [b"", b""],
            "nAA": [0, 0],
        }.items():
            group[name] = values
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = [100.0, 200.0]
        fragments["intensity"] = [1000.0, 2000.0]
    return SimpleNamespace(reference=reference, native=native)


def test_filtered_native_ids_match_positive_charge_reference_order(reference_pair):
    pair = reference_pair
    before = {path: path.read_bytes() for path in (pair.reference, pair.native)}
    validate_reference_pair(pair.reference, pair.native)
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("availability", [[2, 2, 3], [2, 0, 0]])
def test_native_population_must_include_every_available_reference(reference_pair, availability):
    pair = reference_pair
    with h5py.File(pair.reference, "r+") as handle:
        handle["library/precursor_df/charge_observed"][:] = availability
        handle["library/precursor_df/charge"][:] = availability
    with pytest.raises(ValueError, match="spectrum count differs"):
        validate_reference_pair(pair.reference, pair.native)


def test_reference_scoring_charge_must_match_native_availability(reference_pair):
    pair = reference_pair
    with h5py.File(pair.reference, "r+") as handle:
        handle["library/precursor_df/charge"][:] = [2, 2, 3]
    with pytest.raises(ValueError, match="reference charge differs"):
        validate_reference_pair(pair.reference, pair.native)


def test_reordered_native_spectra_cannot_use_dense_ids_of_original_population(reference_pair):
    pair = reference_pair
    with h5py.File(pair.native, "r+") as handle:
        group = handle["library/precursor_df"]
        for name in ("precursor_mz", "precursor_mz_observed", "charge", "charge_observed", "rt", "rt_norm"):
            group[name][:] = group[name][:][::-1]
    with pytest.raises(ValueError, match="differs.*reference spectra in order"):
        validate_reference_pair(pair.reference, pair.native)


@pytest.mark.parametrize(
    ("field", "values", "message"),
    [
        ("spec_idx", [17, 30], "spectrum identifiers differ"),
        ("rt", [10.0, 31.0], "curated rt differs"),
        ("flat_frag_stop_idx", [0, 2], "fragment counts differ"),
    ],
)
def test_native_spectrum_identity_and_fragment_lengths_match_references(reference_pair, field, values, message):
    pair = reference_pair
    with h5py.File(pair.native, "r+") as handle:
        handle[f"library/precursor_df/{field}"][:] = values
    with pytest.raises(ValueError, match=message):
        validate_reference_pair(pair.reference, pair.native)


@pytest.mark.parametrize("identifiers", [[17], [0]])
def test_unfiltered_native_input_preserves_original_or_legacy_identifiers(curated_hdf, tmp_path, identifiers):
    reference = tmp_path / "reference.hdf"
    reference.write_bytes(curated_hdf.read_bytes())
    for path in (reference, curated_hdf):
        with h5py.File(path, "r+") as handle:
            handle["library/precursor_df/spec_idx"][:] = identifiers
    validate_reference_pair(reference, curated_hdf)
