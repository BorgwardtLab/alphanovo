"""Histogram data retain full source populations and per-spectrum boundaries."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.benchmark.isolation_window.reference_histograms import (
    QUANTITIES,
    HistogramUnit,
    app,
    export_histograms,
    histogram_counts,
    reference_offsets,
)


@pytest.fixture
def precursor_metadata():
    return pd.DataFrame(
        {
            "dataset": ["later", "first", "later"],
            "spec_idx": [9, 2, 12],
            "raw_name": ["repeated", "other", "repeated"],
            "source_spec_idx": [7, 1, 7],
            "precursor_mz": [99.5, 200.25, 100.5],
            "precursor_mz_observed": [100.0, 200.0, 100.0],
            "isolation_window_target_mz": [100.0, 200.0, 100.0],
            "isolation_window_lower_offset": [1.0, 2.0, 1.0],
            "isolation_window_upper_offset": [1.0, 2.0, 1.0],
        }
    )


@pytest.fixture
def dataset_definitions():
    return pd.DataFrame({"dataset": ["first", "later"], "search_workflow": ["engine A", "engine B"]})


@pytest.mark.parametrize("unit", list(HistogramUnit))
def test_offsets_use_actual_model_input_for_each_spectrum(precursor_metadata, unit):
    values = reference_offsets(precursor_metadata, precursor_mass_tol=50, unit=unit)
    factor = np.array([10000, 5000, 10000]) if unit == HistogramUnit.ppm else np.ones(3)

    np.testing.assert_array_equal(values["reference_minus_input"], np.array([-0.5, 0.25, 0.5]) * factor)
    np.testing.assert_array_equal(values["window_lower_edge"], np.array([-1, -2, -1]) * factor)
    np.testing.assert_array_equal(values["window_upper_edge"], np.array([1, 2, 1]) * factor)
    np.testing.assert_array_equal(
        values["ppm_lower_edge"], [-50, -50, -50] if unit == "ppm" else [-0.005, -0.01, -0.005]
    )
    np.testing.assert_array_equal(values["ppm_upper_edge"], -values["ppm_lower_edge"])
    assert values["dataset"].tolist() == precursor_metadata["dataset"].tolist()


def test_full_range_grid_preserves_populations_and_exact_boundary_bins(precursor_metadata, dataset_definitions):
    counts, edges = histogram_counts(
        precursor_metadata, dataset_definitions, precursor_mass_tol=50, unit=HistogramUnit.th, bin_width=0.5
    )

    np.testing.assert_array_equal(edges, np.arange(-2, 2.5, 0.5))
    assert counts["dataset"].drop_duplicates().tolist() == ["first", "later"]
    assert set(counts["quantity"]) == set(QUANTITIES)
    for (dataset, _quantity), bins in counts.groupby(["dataset", "quantity"], sort=False):
        assert bins["count"].sum() == {"first": 1, "later": 2}[dataset]
        assert bins["n_spectra"].eq({"first": 1, "later": 2}[dataset]).all()
        assert bins["proportion"].sum() == 1
        assert len(bins) == len(edges) - 1
    references = counts.loc[(counts["dataset"] == "later") & (counts["quantity"] == "reference_minus_input")]
    np.testing.assert_array_equal(references["count"], [0, 0, 0, 1, 0, 1, 0, 0])
    upper = counts.loc[(counts["dataset"] == "first") & (counts["quantity"] == "window_upper_edge")]
    assert upper.iloc[-1]["count"] == 1


@pytest.mark.parametrize("bin_width", [0, -1, float("nan"), float("inf"), 1e-9])
def test_invalid_or_unbounded_bins_fail_explicitly(precursor_metadata, dataset_definitions, bin_width):
    with pytest.raises(ValueError, match="bin|range"):
        histogram_counts(
            precursor_metadata, dataset_definitions, precursor_mass_tol=50, unit=HistogramUnit.th, bin_width=bin_width
        )


@pytest.mark.parametrize("field", ["precursor_mz_observed", "isolation_window_target_mz", "dataset"])
def test_missing_source_fields_are_not_reconstructed(precursor_metadata, field):
    with pytest.raises(ValueError, match=field):
        reference_offsets(precursor_metadata.drop(columns=field), precursor_mass_tol=50, unit=HistogramUnit.th)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_model_input_requires_a_finite_positive_mass(precursor_metadata, value):
    precursor_metadata.loc[0, "precursor_mz_observed"] = value
    with pytest.raises(ValueError, match="finite|positive"):
        reference_offsets(precursor_metadata, precursor_mass_tol=50, unit=HistogramUnit.ppm)


@pytest.mark.parametrize("change", ["missing", "duplicate", "undefined"])
def test_each_dataset_requires_one_declared_search_workflow(precursor_metadata, dataset_definitions, change):
    if change == "missing":
        dataset_definitions = dataset_definitions.iloc[:1]
    elif change == "duplicate":
        dataset_definitions = pd.concat([dataset_definitions, dataset_definitions.iloc[:1]])
    else:
        dataset_definitions.loc[0, "search_workflow"] = None
    with pytest.raises(ValueError, match="exactly one explicit search workflow"):
        histogram_counts(
            precursor_metadata, dataset_definitions, precursor_mass_tol=50, unit=HistogramUnit.th, bin_width=0.5
        )


@pytest.mark.parametrize("extra_upper_offset", [0.0, 0.5])
def test_export_keeps_input_bins_and_reports_actual_window_midpoints(
    tmp_path, precursor_metadata, dataset_definitions, extra_upper_offset
):
    precursor_metadata["isolation_window_upper_offset"] += extra_upper_offset
    offsets, datasets = tmp_path / "precursors.csv", tmp_path / "datasets.csv"
    precursor_metadata.to_csv(offsets, index=False)
    dataset_definitions.to_csv(datasets, index=False)
    output_root = tmp_path / "reference_th"

    definitions = export_histograms(
        offsets,
        datasets,
        precursor_mass_tol=50,
        unit=HistogramUnit.th,
        bin_width=0.5,
        output_root=output_root,
    )

    expected, _edges = histogram_counts(
        precursor_metadata, dataset_definitions, precursor_mass_tol=50, unit=HistogramUnit.th, bin_width=0.5
    )
    pd.testing.assert_frame_equal(pd.read_csv(output_root / "reference_histogram_bins.csv"), expected)
    assert json.loads((output_root / "reference_histogram_definitions.json").read_text()) == definitions
    assert definitions["coordinate"] == "historical model-input m/z"
    assert definitions["maximum_input_to_window_midpoint_th"] == {
        "first": extra_upper_offset / 2,
        "later": extra_upper_offset / 2,
    }
    source = json.loads((output_root / "source.json").read_text())
    assert source["sources"]["offsets"] == str(offsets.resolve())
    assert {path.suffix for path in output_root.iterdir()} == {".csv", ".json", ".log"}
    with pytest.raises(FileExistsError):
        export_histograms(
            offsets,
            datasets,
            precursor_mass_tol=50,
            unit=HistogramUnit.th,
            bin_width=0.5,
            output_root=output_root,
        )


def test_histogram_cli_exports_counts_without_display_options(tmp_path, precursor_metadata, dataset_definitions):
    offsets, datasets = tmp_path / "precursors.csv", tmp_path / "datasets.csv"
    precursor_metadata.to_csv(offsets, index=False)
    dataset_definitions.to_csv(datasets, index=False)
    output_root = tmp_path / "reference_ppm"

    result = CliRunner().invoke(
        app,
        [
            "--offsets",
            str(offsets),
            "--datasets",
            str(datasets),
            "--precursor-mass-tol",
            "50",
            "--bin-width",
            "5000",
            "--unit",
            "ppm",
            "--output-root",
            str(output_root),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads((output_root / "reference_histogram_definitions.json").read_text())["unit"] == "ppm"
    assert (output_root / "reference_histogram_bins.csv").exists()
