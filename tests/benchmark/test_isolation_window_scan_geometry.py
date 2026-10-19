"""Real-scan geometry selection retains the declared acquisition population."""

import hashlib
import json

import h5py
import pandas as pd
import pytest

from experiments.benchmark.isolation_window.scan_geometry import SOURCE_COLUMNS, export_geometry, select_typical_scan
from experiments.benchmark.isolation_window.scan_geometry_plot import load_scan_example


@pytest.fixture
def scan_metadata():
    return pd.DataFrame(
        {
            "dataset": ["first"] * 5,
            "spec_idx": [10, 20, 30, 40, 50],
            "source_spec_idx": [1, 2, 3, 4, 5],
            "raw_name": ["run"] * 5,
            "metadata_project_name": ["project"] * 5,
            "metadata_partition_name": ["partition"] * 5,
            "metadata_raw_name": ["run"] * 5,
            "rt": [1.0, 2.0, 3.0, 4.0, 5.0],
            "charge": [2] * 5,
            "precursor_mz": [499.9, 549.9, 599.9, 649.9, 699.9],
            "precursor_mz_observed": [500.0, 550.0, 600.0, 650.0, 700.0],
            "isolation_window_target_mz": [500.0, 550.0, 600.0, 650.0, 700.0],
            "isolation_window_lower_offset": [0.4, 0.5, 0.7, 0.7, 1.0],
            "isolation_window_upper_offset": [0.4, 0.5, 0.7, 0.7, 1.0],
        }
    )


@pytest.fixture
def geometry_sources(tmp_path, scan_metadata):
    hdf_dir = tmp_path / "source"
    hdf_dir.mkdir()
    hdf_path = hdf_dir / "first.hdf"
    with h5py.File(hdf_path, "w") as handle:
        for name in (*SOURCE_COLUMNS, "metadata_partition_name", "metadata_raw_name"):
            handle.create_dataset(f"library/precursor_df/{name}", data=scan_metadata[name].to_list())
        handle.create_dataset("library/fragment_df/mz", data=[100.0, 200.0])
    datasets_csv = tmp_path / "datasets.csv"
    datasets_csv.write_text("dataset,acquisition_project\nfirst,project\n")
    return hdf_dir, hdf_path, datasets_csv


@pytest.fixture
def measured_scan(tmp_path, scan_metadata):
    root = tmp_path / "measured"
    root.mkdir()
    selection = select_typical_scan(scan_metadata)
    (root / "selection.json").write_text(json.dumps(selection))
    spectrum = root / "ms1_spectrum.csv"
    spectrum.write_text("mz,intensity\n599.9,10\n600.0001,100\n600.1,25\n")
    raw = {
        "source": "/reference/project/run.raw",
        "source_unchanged": True,
        "source_sha256_before": "a" * 64,
        "source_sha256_after": "a" * 64,
        "ms2_native_scan": 4,
        "ms2_retention_time_min": 3.0,
        "isolation_centre_mz": 600.0,
        "isolation_width_th": 1.4,
        "monoisotopic_mz_trailer_raw": "600.0001",
        "monoisotopic_mz_trailer": 600.0001,
        "ms1_native_scan": 1,
        "ms2_trailer": {"Master Scan Number:": "1"},
        "ms1_exported_points": 3,
        "ms1_spectrum_sha256": hashlib.sha256(spectrum.read_bytes()).hexdigest(),
    }
    (root / "scan_metadata.json").write_text(json.dumps(raw))
    return root


def test_scan_example_preserves_independent_measured_precursor(measured_scan):
    example = load_scan_example(measured_scan)

    assert example["raw"]["monoisotopic_mz_trailer"] == 600.0001
    assert example["selection"]["selected"]["precursor_mz_observed"] == 600.0
    assert example["peaks"].intensity.tolist() == [10, 100, 25]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("source", "/reference/project/different.raw", "different acquisition"),
        ("ms2_native_scan", 8, "different MS2"),
        ("isolation_width_th", 2.0, "isolation widths disagree"),
        ("ms1_native_scan", 2, "instrument-associated master"),
        ("monoisotopic_mz_trailer_raw", "0", "direct monoisotopic"),
    ],
)
def test_measured_scan_cannot_be_replaced_by_other_acquisition_or_source_field(measured_scan, field, value, error):
    receipt = measured_scan / "scan_metadata.json"
    raw = json.loads(receipt.read_text())
    raw[field] = value
    receipt.write_text(json.dumps(raw))

    with pytest.raises(ValueError, match=error):
        load_scan_example(measured_scan)


def test_changed_measured_ms1_spectrum_is_rejected(measured_scan):
    spectrum = measured_scan / "ms1_spectrum.csv"
    spectrum.write_text(spectrum.read_text().replace("600.0001,100", "600.0001,1"))

    with pytest.raises(ValueError, match="differs from its RAW extraction receipt"):
        load_scan_example(measured_scan)


def test_selection_uses_real_scan_at_both_full_cohort_medians(scan_metadata):
    report = select_typical_scan(scan_metadata)

    assert report["n_spectra"] == 5
    assert report["medians"] == {"model_input_mz": 600.0, "isolation_window_width_th": 1.4}
    assert report["distance"] == 0
    assert report["selected"] == scan_metadata.iloc[2].to_dict()
    assert report["selected"]["precursor_mz"] != report["selected"]["precursor_mz_observed"]
    changed_labels = scan_metadata.assign(precursor_mz=100.0)
    assert select_typical_scan(changed_labels)["selected"]["spec_idx"] == 30


def test_width_distance_can_outweigh_nearest_precursor(scan_metadata):
    spectra = scan_metadata.iloc[:3].copy()
    spectra["precursor_mz_observed"] = [500.0, 600.0, 700.0]
    spectra["isolation_window_lower_offset"] = [0.7, 0.4, 0.7]
    spectra["isolation_window_upper_offset"] = [0.7, 0.4, 0.7]

    report = select_typical_scan(spectra)

    assert report["selected"]["spec_idx"] == 10
    assert report["distance"] == pytest.approx(100 / 600)


def test_repeated_acquisition_appearances_remain_in_median_population(scan_metadata):
    spectra = scan_metadata.copy()
    spectra["precursor_mz_observed"] = [500.0, 500.0, 500.0, 600.0, 700.0]
    spectra["source_spec_idx"] = [1, 1, 1, 2, 3]
    spectra["isolation_window_lower_offset"] = 0.7
    spectra["isolation_window_upper_offset"] = 0.7

    report = select_typical_scan(spectra)

    assert report["n_spectra"] == 5
    assert report["medians"]["model_input_mz"] == 500.0
    assert report["selected"]["spec_idx"] == 10


def test_ties_are_stable_under_source_and_dataset_reordering(scan_metadata):
    spectra = scan_metadata.iloc[:4].copy()
    spectra["dataset"] = ["second", "first", "first", "second"]
    spectra["spec_idx"] = [3, 10, 2, 0]
    spectra["precursor_mz_observed"] = [400.0, 600.0, 400.0, 600.0]
    spectra["isolation_window_lower_offset"] = 0.7
    spectra["isolation_window_upper_offset"] = 0.7

    report = select_typical_scan(spectra)

    assert report["selected"]["dataset"] == "first"
    assert report["selected"]["spec_idx"] == 2
    assert select_typical_scan(spectra.iloc[::-1]) == report


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("spec_idx", 10, "exactly one"),
        ("precursor_mz_observed", float("nan"), "finite"),
        ("isolation_window_lower_offset", -0.7, "nonnegative"),
        ("source_spec_idx", -1, "invalid source"),
    ],
)
def test_invalid_spectrum_identity_or_geometry_fails_without_population_filtering(scan_metadata, field, value, error):
    spectra = scan_metadata.copy()
    spectra.loc[1, field] = value
    with pytest.raises(ValueError, match=error):
        select_typical_scan(spectra)


def test_export_binds_original_metadata_and_preserves_sources(tmp_path, geometry_sources):
    hdf_dir, hdf_path, datasets_csv = geometry_sources
    before = hashlib.sha256(hdf_path.read_bytes()).hexdigest()
    output = tmp_path / "geometry/scan.json"

    report = export_geometry(hdf_dir, datasets_csv, output)

    assert json.loads(output.read_text()) == report
    assert report["selected"]["source_spec_idx"] == 3
    assert report["dataset_spectrum_counts"] == {"first": 5}
    assert report["sources"][0]["path"] == str(hdf_path.resolve())
    assert report["sources"][0]["physical_identity"]["inode"] == hdf_path.stat().st_ino
    assert report["datasets"]["sha256"] == hashlib.sha256(datasets_csv.read_bytes()).hexdigest()
    assert report["semantics"]["observed_ms1"].startswith("not supplied")
    assert hashlib.sha256(hdf_path.read_bytes()).hexdigest() == before


def test_metadata_digest_tracks_precursor_changes_without_hashing_peak_arrays(tmp_path, geometry_sources):
    hdf_dir, hdf_path, datasets_csv = geometry_sources
    first = export_geometry(hdf_dir, datasets_csv, tmp_path / "first.json")
    with h5py.File(hdf_path, "r+") as handle:
        handle["library/fragment_df/mz"][:] = [300.0, 400.0]
    changed_peaks = export_geometry(hdf_dir, datasets_csv, tmp_path / "changed_peaks.json")
    with h5py.File(hdf_path, "r+") as handle:
        handle["library/precursor_df/rt"][0] = 1.1
    changed_metadata = export_geometry(hdf_dir, datasets_csv, tmp_path / "changed_metadata.json")

    assert first["sources"][0]["metadata_sha256"] == changed_peaks["sources"][0]["metadata_sha256"]
    assert first["sources"][0]["metadata_sha256"] != changed_metadata["sources"][0]["metadata_sha256"]


def test_export_rejects_wrong_acquisition_project(tmp_path, geometry_sources):
    hdf_dir, _hdf_path, datasets_csv = geometry_sources
    datasets_csv.write_text("dataset,acquisition_project\nfirst,other\n")
    output = tmp_path / "scan.json"

    with pytest.raises(ValueError, match="acquisition project disagrees"):
        export_geometry(hdf_dir, datasets_csv, output)
    assert not output.exists()


def test_export_cannot_write_inside_sources_or_replace_existing_receipt(tmp_path, geometry_sources):
    hdf_dir, _hdf_path, datasets_csv = geometry_sources
    with pytest.raises(ValueError, match="outside the read-only"):
        export_geometry(hdf_dir, datasets_csv, hdf_dir / "scan.json")
    output = tmp_path / "scan.json"
    output.write_text("original receipt\n")
    with pytest.raises(FileExistsError):
        export_geometry(hdf_dir, datasets_csv, output)
    assert output.read_text() == "original receipt\n"
