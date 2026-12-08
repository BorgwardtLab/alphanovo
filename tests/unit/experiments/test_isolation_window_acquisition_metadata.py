"""Recorded acquisition measurements preserve spectrum and label alignment."""

import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from experiments.ablations.isolation_window.acquisition_metadata import finalize


@pytest.fixture
def acquisition_join(tmp_path):
    output = tmp_path / "prepared"
    (output / "raw").mkdir(parents=True)
    spectra = pd.DataFrame(
        {
            "dataset": ["species"] * 3,
            "metadata_project_name": ["study"] * 3,
            "normalized_raw_name": ["acquisition"] * 3,
            "source_spec_idx": [11, 5, 11],
            "spec_idx": [91, 27, 83],
            "sequence": ["PEPTIDE", "ALANINE", "MASS"],
            "rt": [1.25, 2.0, 1.25],
            "isolation_window_target_mz": [500.0, 600.0, 500.0],
            "isolation_window_lower_offset": [1.25, 0.5, 1.25],
            "isolation_window_upper_offset": [0.75, 1.5, 0.75],
        }
    )
    raw = (
        spectra.iloc[[1, 0]]
        .drop(columns=["spec_idx", "sequence"])
        .rename(
            columns={
                column: f"raw_{column}"
                for column in spectra
                if column == "rt" or column.startswith("isolation_window_")
            }
        )
    )
    spectra.to_csv(output / "source_offsets.csv", index=False)
    raw.to_csv(output / "raw/000.csv", index=False)
    (output / "acquisition_tasks.json").write_text(json.dumps([{"task": 0}]))
    return output, spectra


def test_acquisition_join_retains_distinct_labels_on_repeated_scans_and_original_order(acquisition_join):
    output, spectra = acquisition_join
    finalize(output)
    joined = pd.read_csv(output / "offsets.csv", float_precision="round_trip")
    assert_frame_equal(joined[spectra.columns], spectra, check_exact=True)
    assert joined.raw_rt.tolist() == [1.25, 2.0, 1.25]
    assert joined.raw_isolation_window_target_mz.tolist() == [500.0, 600.0, 500.0]


@pytest.mark.parametrize(
    "column", ["rt", "isolation_window_target_mz", "isolation_window_lower_offset", "isolation_window_upper_offset"]
)
def test_acquisition_join_rejects_recorded_time_or_window_mismatches(acquisition_join, column):
    output, _ = acquisition_join
    path = output / "raw/000.csv"
    raw = pd.read_csv(path)
    raw.loc[0, f"raw_{column}"] += 0.125
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"Recorded acquisition differs from HDF: {column}"):
        finalize(output)


def test_acquisition_join_rejects_missing_scan_measurements(acquisition_join):
    output, _ = acquisition_join
    path = output / "raw/000.csv"
    pd.read_csv(path).iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Every spectrum-label entry requires recorded acquisition metadata"):
        finalize(output)
