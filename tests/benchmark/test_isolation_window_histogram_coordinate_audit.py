"""Midpoint relabelling requires a portable proof from original metadata."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.isolation_window.histogram_coordinate_audit import (
    export_coordinate_audit,
    load_coordinate_audit,
)
from experiments.benchmark.isolation_window.reference_histograms import HistogramUnit, histogram_counts
from experiments.benchmark.isolation_window.scan_geometry import export_geometry


@pytest.fixture
def audit_inputs(tmp_path):
    def write(*, lower=0.7, upper=0.7):
        source_dir = tmp_path / "hdf"
        source_dir.mkdir()
        hdf_path = source_dir / "first.hdf"
        columns = {
            "spec_idx": [1, 2],
            "source_spec_idx": [10, 20],
            "raw_name": ["run", "run"],
            "metadata_project_name": ["project", "project"],
            "metadata_partition_name": ["partition", "partition"],
            "metadata_raw_name": ["run", "run"],
            "rt": [1.0, 2.0],
            "charge": [2, 2],
            "precursor_mz": [500.01, 599.99],
            "precursor_mz_observed": [500.0 + 1e-12, 600.0],
            "isolation_window_target_mz": [500.0, 600.0],
            "isolation_window_lower_offset": [lower, lower],
            "isolation_window_upper_offset": [upper, upper],
        }
        with h5py.File(hdf_path, "w") as handle:
            for name, values in columns.items():
                handle.create_dataset(f"library/precursor_df/{name}", data=values)
        datasets_path = tmp_path / "datasets.csv"
        datasets_path.write_text("dataset,acquisition_project\nfirst,project\n")
        selection_path = tmp_path / "selection.json"
        export_geometry(source_dir, datasets_path, selection_path)
        histogram_path = tmp_path / "histogram.csv"
        counts, _ = histogram_counts(
            pd.DataFrame(columns).assign(dataset="first"),
            pd.DataFrame({"dataset": ["first"], "search_workflow": ["search"]}),
            precursor_mass_tol=20,
            unit=HistogramUnit.th,
            bin_width=0.01,
        )
        counts.to_csv(histogram_path, index=False)
        return hdf_path, selection_path, histogram_path, tmp_path / "coordinate_audit.json"

    return write


def test_audit_binds_midpoint_equivalence_and_loads_without_original_hdf(audit_inputs):
    hdf_path, selection_path, histogram_path, output = audit_inputs()

    report = export_coordinate_audit(selection_path, histogram_path, ["first"], output)

    measurement = report["measurements"][0]
    assert measurement["n_spectra"] == 2
    assert 0 < measurement["max_abs_input_minus_window_midpoint_th"] < 1e-9
    assert measurement["max_abs_input_minus_window_midpoint_th"] == measurement["max_abs_input_minus_target_th"]
    assert measurement["max_abs_lower_minus_upper_offset_th"] == 0
    assert report["numerical_rebinning"] is False
    hdf_path.unlink()
    assert load_coordinate_audit(output, selection_path, histogram_path, ["first"]) == report


def test_asymmetric_windows_cannot_be_proved_by_input_target_agreement(audit_inputs):
    _hdf_path, selection_path, histogram_path, output = audit_inputs(lower=0.5, upper=0.9)

    with pytest.raises(ValueError, match="not centred.*midpoint"):
        export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    assert not output.exists()


@pytest.mark.parametrize("changed_input", ["selection", "histogram"])
def test_portable_loader_rejects_changed_saved_inputs(audit_inputs, changed_input):
    _hdf_path, selection_path, histogram_path, output = audit_inputs()
    export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    path = selection_path if changed_input == "selection" else histogram_path
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="differs from the coordinate audit"):
        load_coordinate_audit(output, selection_path, histogram_path, ["first"])


def test_producer_rejects_original_source_changed_since_selection(audit_inputs):
    hdf_path, selection_path, histogram_path, output = audit_inputs()
    with h5py.File(hdf_path, "r+") as handle:
        handle["library/precursor_df/precursor_mz_observed"][0] = 500.1

    with pytest.raises(ValueError, match="differs from the selection receipt"):
        export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    assert not output.exists()


def test_producer_checks_metadata_fingerprint_when_physical_identity_matches(audit_inputs):
    _hdf_path, selection_path, histogram_path, output = audit_inputs()
    selection = json.loads(selection_path.read_text())
    selection["sources"][0]["metadata_sha256"] = "0" * 64
    selection_path.write_text(json.dumps(selection))

    with pytest.raises(ValueError, match="precursor metadata differs from the selection receipt"):
        export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    assert not output.exists()


def test_displayed_datasets_and_complete_histogram_population_are_required(audit_inputs):
    _hdf_path, selection_path, histogram_path, output = audit_inputs()
    with pytest.raises(ValueError, match="requires one original HDF identity"):
        export_coordinate_audit(selection_path, histogram_path, ["other"], output)
    histogram = pd.read_csv(histogram_path)
    nonzero = histogram.index[histogram.quantity.eq("reference_minus_input") & histogram["count"].gt(0)][0]
    histogram.loc[nonzero, "count"] = 0
    histogram.to_csv(histogram_path, index=False)
    with pytest.raises(ValueError, match="complete reference-spectrum population"):
        export_coordinate_audit(selection_path, histogram_path, ["first"], output)


def test_loader_rejects_an_unproven_or_weakened_coordinate_claim(audit_inputs):
    _hdf_path, selection_path, histogram_path, output = audit_inputs()
    report = export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    report["measurements"][0]["max_abs_input_minus_window_midpoint_th"] = 1e-8
    output.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="exceeds the audited midpoint tolerance"):
        load_coordinate_audit(output, selection_path, histogram_path, ["first"])
    report["tolerance_th"] = 1e-6
    output.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="at most 1e-9"):
        load_coordinate_audit(output, selection_path, histogram_path, ["first"])


@pytest.mark.parametrize("change", ["shifted_bins", "ppm", "wrong_counts", "missing_window", "noncontiguous"])
def test_audit_rejects_histograms_unbound_to_source_coordinates(audit_inputs, change):
    _hdf_path, selection_path, histogram_path, output = audit_inputs()
    histogram = pd.read_csv(histogram_path, float_precision="round_trip")
    if change == "shifted_bins":
        histogram[["bin_left", "bin_right"]] += 100
    elif change == "ppm":
        histogram[["bin_left", "bin_right"]] *= 1e6 / 500
    elif change == "wrong_counts":
        mask = histogram.quantity.eq("reference_minus_input")
        counts = histogram.loc[mask, "count"].to_numpy()
        histogram.loc[mask, "count"] = np.roll(counts, len(counts) // 2)
    elif change == "missing_window":
        histogram = histogram.loc[histogram.quantity.ne("window_lower_edge")]
    else:
        histogram.loc[0, "bin_right"] += 0.001
    histogram.to_csv(histogram_path, index=False)

    with pytest.raises(ValueError, match="source coordinates|Missing source histogram|contiguous"):
        export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    assert not output.exists()


def test_portable_loader_rejects_audit_without_source_histogram_proof(audit_inputs):
    _hdf_path, selection_path, histogram_path, output = audit_inputs()
    report = export_coordinate_audit(selection_path, histogram_path, ["first"], output)
    del report["histogram_quantities"]
    output.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="Regenerate the coordinate audit"):
        load_coordinate_audit(output, selection_path, histogram_path, ["first"])
