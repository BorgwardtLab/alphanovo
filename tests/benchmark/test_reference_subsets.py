import os

import h5py
import numpy as np
import pytest
from alphabase.spectral_library.flat import SpecLibFlat

from experiments.benchmark import reference_subsets
from experiments.benchmark.reference_subsets import subset_reference_hdf


@pytest.fixture
def reference_hdf(tmp_path):
    path = tmp_path / "source.hdf"
    with h5py.File(path, "w") as handle:
        handle.attrs["generation"] = np.uint16(4)
        library = handle.create_group("library")
        library.attrs["producer"] = "native source"
        library.create_dataset("calibration", data=np.float32(1.25)).attrs["unit"] = "ratio"
        precursor = library.create_group("precursor_df")
        precursor.attrs["identity"] = "reference spectra"
        columns = {
            "spec_idx": np.asarray([13, 22, 37, 48], dtype=np.int32),
            "source_spec_idx": np.asarray([103, 102, 101, 100], dtype=np.uint32),
            "flat_frag_start_idx": np.asarray([0, 2, 3, 5], dtype=np.uint32),
            "flat_frag_stop_idx": np.asarray([2, 3, 5, 8], dtype=np.uint32),
            "sequence": ["PEPTIDE", "AMPEPTIDE", "ACDE", "QPEPTIDE"],
            "mods": ["", "MassShift:-29.992806@M", "", "Gln->pyro-Glu@Q^Any_N-term"],
            "mod_sites": ["", "2", "", "1"],
            "charge": np.asarray([2, 0, 3, 4], dtype=np.int8),
            "charge_observed": np.asarray([2, 0, 3, 4], dtype=np.int16),
            "precursor_mz_observed": [500.123456789, 600.234567891, 700.345678912, 800.456789123],
            "precursor_mz": [500.123456789, 600.234567891, 700.345678912, 800.456789123],
            "isolation_window_target_mz": [500.1, 600.2, 700.3, 800.4],
            "isolation_window_lower_offset": np.asarray([0.7, 0.8, 0.9, 1.0], dtype=np.float32),
            "isolation_window_upper_offset": np.asarray([1.0, 0.9, 0.8, 0.7], dtype=np.float32),
            "rt": np.asarray([1.2, 1.3, 1.4, 1.5], dtype=np.float32),
            "raw_file": np.asarray([b"first.raw", b"second.raw", b"third.raw", b"fourth.raw"]),
        }
        for name, values in columns.items():
            dtype = h5py.string_dtype("utf-8") if name in {"sequence", "mods", "mod_sites"} else None
            precursor.create_dataset(name, data=values, dtype=dtype).attrs["source_field"] = name
        fragments = library.create_group("fragment_df")
        fragments.attrs["identity"] = "raw peaks"
        fragments.create_dataset("mz", data=np.arange(8, dtype=np.float64) + 100.123456789, compression="gzip")
        fragments.create_dataset("intensity", data=np.arange(8, dtype=np.float32), compression="lzf")
        fragments.create_dataset("annotation", data=np.arange(8, dtype=np.int16))
        fragments["mz"].attrs["unit"] = "m/z"
        for name in ("protein_df", "fragment_mz_df", "fragment_intensity_df"):
            library.create_group(name).attrs["empty"] = True
        library.create_dataset("empty_metadata", shape=(0, 4), dtype=np.float32)
    return path


def test_subset_preserves_selected_references_acquisition_fields_and_every_fragment_column(reference_hdf, tmp_path):
    original_bytes = reference_hdf.read_bytes()
    reference_hdf.chmod(0o444)
    destination = tmp_path / "subset/run.hdf"

    assert subset_reference_hdf(reference_hdf, destination, [1, 3]) == destination

    assert reference_hdf.read_bytes() == original_bytes
    assert not destination.samefile(reference_hdf)
    with h5py.File(reference_hdf, "r") as original, h5py.File(destination, "r") as subset:
        assert dict(subset.attrs) == dict(original.attrs)
        assert dict(subset["library"].attrs) == dict(original["library"].attrs)
        assert subset["library/calibration"][()] == original["library/calibration"][()]
        assert dict(subset["library/calibration"].attrs) == dict(original["library/calibration"].attrs)
        precursor, source = subset["library/precursor_df"], original["library/precursor_df"]
        assert set(precursor) == set(source)
        assert dict(precursor.attrs) == dict(source.attrs)
        for name, column in precursor.items():
            assert column.dtype == source[name].dtype
            assert dict(column.attrs) == dict(source[name].attrs)
            if name not in {"spec_idx", "flat_frag_start_idx", "flat_frag_stop_idx"}:
                np.testing.assert_array_equal(column[:], source[name][[1, 3]])
        np.testing.assert_array_equal(precursor["spec_idx"][:], [0, 1])
        np.testing.assert_array_equal(precursor["flat_frag_start_idx"][:], [0, 1])
        np.testing.assert_array_equal(precursor["flat_frag_stop_idx"][:], [1, 4])
        np.testing.assert_array_equal(precursor["charge"][:], [0, 4])
        assert precursor["mods"].asstr()[:].tolist() == ["MassShift:-29.992806@M", "Gln->pyro-Glu@Q^Any_N-term"]
        fragments, source_fragments = subset["library/fragment_df"], original["library/fragment_df"]
        assert set(fragments) == set(source_fragments)
        assert dict(fragments.attrs) == dict(source_fragments.attrs)
        for name, column in fragments.items():
            np.testing.assert_array_equal(column[:], source_fragments[name][[2, 5, 6, 7]])
            assert column.dtype == source_fragments[name].dtype
            assert dict(column.attrs) == dict(source_fragments[name].attrs)
        assert subset["library/empty_metadata"].shape == (0, 4)
        assert dict(subset["library/protein_df"].attrs) == dict(original["library/protein_df"].attrs)


def test_subset_remains_loadable_by_the_native_flat_library_reader(reference_hdf, tmp_path):
    destination = subset_reference_hdf(reference_hdf, tmp_path / "subset.hdf", [1, 3])
    library = SpecLibFlat()

    library.load_hdf(str(destination))

    assert library.precursor_df["spec_idx"].tolist() == [0, 1]
    assert library.precursor_df["charge_observed"].tolist() == [0, 4]
    assert library.precursor_df["mods"].tolist() == ["MassShift:-29.992806@M", "Gln->pyro-Glu@Q^Any_N-term"]
    assert len(library.fragment_df) == 4
    np.testing.assert_array_equal(library.fragment_df["annotation"].to_numpy(), [2, 5, 6, 7])


def test_bounded_copying_preserves_contiguous_spectra_across_buffer_boundaries(reference_hdf, tmp_path, monkeypatch):
    monkeypatch.setattr(reference_subsets, "_COPY_ELEMENTS", 2)

    destination = subset_reference_hdf(reference_hdf, tmp_path / "subset.hdf", np.arange(4, dtype=np.int32))

    with h5py.File(reference_hdf, "r") as original, h5py.File(destination, "r") as subset:
        for name, column in original["library/precursor_df"].items():
            expected = np.arange(4) if name == "spec_idx" else column[:]
            np.testing.assert_array_equal(subset[f"library/precursor_df/{name}"][:], expected)
        for name, column in original["library/fragment_df"].items():
            np.testing.assert_array_equal(subset[f"library/fragment_df/{name}"][:], column[:])


@pytest.mark.parametrize("table", ["precursor_df", "fragment_df"])
def test_misaligned_table_columns_fail_without_writing(reference_hdf, tmp_path, table):
    with h5py.File(reference_hdf, "r+") as handle:
        handle[f"library/{table}/misaligned"] = [1]
    destination = tmp_path / "subset.hdf"

    with pytest.raises(ValueError, match="equal nonempty lengths"):
        subset_reference_hdf(reference_hdf, destination, [1])

    assert not destination.exists()


@pytest.mark.parametrize("indices", [[], [1, 1], [2, 1], [-1], [4], [1.0], [True], [np.bool_(1)], [[1]]])
def test_invalid_spectrum_positions_fail_without_writing(reference_hdf, tmp_path, indices):
    destination = tmp_path / "subset.hdf"
    original_bytes = reference_hdf.read_bytes()

    with pytest.raises(ValueError, match="source_rows"):
        subset_reference_hdf(reference_hdf, destination, indices)

    assert reference_hdf.read_bytes() == original_bytes
    assert not destination.exists()
    assert not list(tmp_path.glob(".subset.hdf.*"))


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_source_alias_destinations_are_rejected(reference_hdf, tmp_path, alias):
    destination = reference_hdf if alias == "same" else tmp_path / "alias.hdf"
    if alias == "symlink":
        destination.symlink_to(reference_hdf)
    elif alias == "hardlink":
        os.link(reference_hdf, destination)
    original_bytes = reference_hdf.read_bytes()

    with pytest.raises(ValueError, match="immutable source"):
        subset_reference_hdf(reference_hdf, destination, [1])

    assert reference_hdf.read_bytes() == original_bytes


@pytest.mark.parametrize("dangling", [False, True])
def test_existing_destination_is_never_replaced(reference_hdf, tmp_path, dangling):
    destination = tmp_path / "existing.hdf"
    if dangling:
        destination.symlink_to(tmp_path / "absent.hdf")
    else:
        destination.write_bytes(b"existing output")

    with pytest.raises(FileExistsError, match="already exists"):
        subset_reference_hdf(reference_hdf, destination, [1])

    assert destination.is_symlink() if dangling else destination.read_bytes() == b"existing output"


@pytest.mark.parametrize(
    ("column", "value"), [("flat_frag_start_idx", 8), ("flat_frag_stop_idx", 2), ("flat_frag_stop_idx", 9)]
)
def test_malformed_fragment_spans_abort(reference_hdf, tmp_path, column, value):
    with h5py.File(reference_hdf, "r+") as handle:
        handle[f"library/precursor_df/{column}"][1] = value
    destination = tmp_path / "subset.hdf"

    with pytest.raises(ValueError, match="fragment spans"):
        subset_reference_hdf(reference_hdf, destination, [1])

    assert not destination.exists()


@pytest.mark.parametrize(("column", "value"), [("mz", np.nan), ("mz", 0), ("intensity", np.inf), ("intensity", -1)])
def test_invalid_selected_peaks_abort_and_remove_temporary_output(reference_hdf, tmp_path, column, value):
    with h5py.File(reference_hdf, "r+") as handle:
        handle[f"library/fragment_df/{column}"][2] = value
    original_bytes = reference_hdf.read_bytes()
    destination = tmp_path / "subset.hdf"

    with pytest.raises(ValueError, match="invalid fragment"):
        subset_reference_hdf(reference_hdf, destination, [1])

    assert reference_hdf.read_bytes() == original_bytes
    assert not destination.exists()
    assert not list(tmp_path.glob(".subset.hdf.*"))


@pytest.mark.parametrize("group", ["protein_df", "fragment_mz_df", "fragment_intensity_df", "mod_seq_df"])
def test_nonempty_auxiliary_matrices_require_explicit_alignment_support(reference_hdf, tmp_path, group):
    with h5py.File(reference_hdf, "r+") as handle:
        auxiliary = handle["library"].require_group(group)
        auxiliary["per_spectrum"] = np.ones((4, 2), dtype=np.float32)
    destination = tmp_path / "subset.hdf"

    with pytest.raises(ValueError, match="unsupported nonempty"):
        subset_reference_hdf(reference_hdf, destination, [1])

    assert not destination.exists()
    assert not list(tmp_path.glob(".subset.hdf.*"))


def test_install_race_preserves_the_other_writer_and_cleans_temporary_output(reference_hdf, tmp_path, monkeypatch):
    destination = tmp_path / "subset.hdf"
    link = os.link

    def concurrent_link(temporary, target):
        target.write_bytes(b"concurrent output")
        link(temporary, target)

    monkeypatch.setattr(reference_subsets.os, "link", concurrent_link)

    with pytest.raises(FileExistsError):
        subset_reference_hdf(reference_hdf, destination, [1, 3])

    assert destination.read_bytes() == b"concurrent output"
    assert not list(tmp_path.glob(".subset.hdf.*"))


def test_copy_failure_does_not_leave_partial_outputs(reference_hdf, tmp_path, monkeypatch):
    destination = tmp_path / "subset.hdf"

    def fail_copy(*args):
        raise OSError("injected fragment copy failure")

    monkeypatch.setattr(reference_subsets, "_copy_fragments", fail_copy)

    with pytest.raises(OSError, match="injected fragment copy failure"):
        subset_reference_hdf(reference_hdf, destination, [1, 3])

    assert not destination.exists()
    assert not list(tmp_path.glob(".subset.hdf.*"))
