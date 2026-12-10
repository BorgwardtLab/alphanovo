import numpy as np
import pyarrow as pa
import pytest

from experiments.ablations.inference.window_inputs import add_isolation_windows


@pytest.fixture
def precursors():
    return {
        "metadata_project_name": np.array([b"p", b"p"]),
        "raw_name": np.array([b"r", b"r"]),
        "source_spec_idx": np.array([7, 3]),
        "precursor_mz_observed": np.array([500.0, 600.0]),
        "isolation_window_target_mz": np.array([500.1, 600.1]),
        "isolation_window_lower_offset": np.array([0.7, 0.8]),
        "isolation_window_upper_offset": np.array([0.9, 1.0]),
    }


def _table(source_spec_idx, observed):
    return pa.table(
        {
            "metadata_project_name": ["p"] * len(observed),
            "raw_name": ["r"] * len(observed),
            "source_spec_idx": source_spec_idx,
            "precursor_mz_observed": observed,
        }
    )


def test_windows_follow_arrow_order(precursors):
    joined = add_isolation_windows(_table([3, 7], [600.0, 500.0]), precursors)

    assert joined["isolation_window_target_mz"].to_pylist() == [600.1, 500.1]
    assert joined["isolation_window_lower_offset"].to_pylist() == [0.8, 0.7]


@pytest.mark.parametrize(
    ("source_spec_idx", "observed", "message"),
    [([3, 9], [600.0, 500.0], "spectra differ"), ([3, 7], [600.0, 500.5], "disagree")],
)
def test_mismatched_spectra_fail(precursors, source_spec_idx, observed, message):
    with pytest.raises(ValueError, match=message):
        add_isolation_windows(_table(source_spec_idx, observed), precursors)


def test_chimeric_scans_share_their_window(precursors):
    chimeric = {name: np.append(values, values[:1]) for name, values in precursors.items()}

    joined = add_isolation_windows(_table([7, 3, 7], [500.0, 600.0, 500.0]), chimeric)
    assert joined["isolation_window_target_mz"].to_pylist() == [500.1, 600.1, 500.1]

    chimeric["isolation_window_target_mz"][-1] = 500.2
    with pytest.raises(ValueError, match="disagree on their precursor window"):
        add_isolation_windows(_table([7, 3, 7], [500.0, 600.0, 500.0]), chimeric)
