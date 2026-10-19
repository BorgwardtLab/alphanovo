"""Gated-event verification, compensation and display accounting."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("flowkit", reason="Install the dark-immunopeptidome extra to test flow transformations")

from flowkit import transforms

from experiments.dark_immunopeptidome import flow, flow_display


@pytest.fixture
def log_spec():
    return {"offset": 10, "decades": 4}


def test_compensation_recovers_true_intensities_and_retains_negatives():
    spill = np.array([[1, 0.2], [0.1, 1]])
    true = np.array([[100, 50], [10, -2]])
    measured = np.array([[105, 70], [9.8, 0]])
    np.testing.assert_allclose(flow.compensate(measured, spill), true, atol=1e-12)
    assert not np.allclose(flow.compensate(true, spill), true)


def test_histograms_normalize_each_peak_and_account_for_every_event(log_spec):
    values = np.array([-1, 0, 9, 10, 20, 100, 1e5, 1e5 + 1, np.nan])
    bins, counts = flow.histogram(values, log_spec, 4)
    assert bins["count"].tolist() == [2, 1, 0, 1]
    assert bins.height.tolist() == [1, 0.5, 0, 0.5]
    assert counts["below_display"] == 3
    assert counts["above_display"] == 1
    assert counts["nonfinite"] == 1
    assert counts["nonpositive"] == 2
    assert sum(counts[k] for k in ("displayed_cells", "below_display", "above_display", "nonfinite")) == len(values)
    repeated, _ = flow.histogram(np.repeat(values, 3), log_spec, 4)
    np.testing.assert_array_equal(repeated.height, bins.height)


def test_display_smoothing_preserves_counts_and_uses_log10_bandwidth(log_spec):
    values = np.array([1000.0] * 9 + [-2.0, 1e6])
    bins, accounting = flow.histogram(values, log_spec, 80)
    smoothed = flow.smooth_histogram(bins, log_spec["decades"], 0.05)
    pd.testing.assert_frame_equal(smoothed[bins.columns], bins)
    assert smoothed.smoothed_count.sum() == pytest.approx(accounting["displayed_cells"])
    peak = smoothed.smoothed_height.idxmax()
    assert smoothed.smoothed_height[peak] == 1
    assert smoothed.smoothed_height[peak + 1] == pytest.approx(np.exp(-0.5))
    assert smoothed.smoothed_height[peak + 2] == pytest.approx(np.exp(-2))
    assert accounting["below_display"] == accounting["above_display"] == 1
    doubled = bins.assign(count=bins["count"] * 2)
    np.testing.assert_allclose(flow.smooth_histogram(doubled, 4, 0.05).smoothed_height, smoothed.smoothed_height)
    boundary_bins, boundary_counts = flow.histogram(np.array([10.0, 1e5]), log_spec, 80)
    boundary_smoothed = flow.smooth_histogram(boundary_bins, 4, 0.05)
    assert boundary_smoothed.smoothed_count.sum() == pytest.approx(boundary_counts["displayed_cells"])


def test_workspace_transforms_preserve_flowjo_scale():
    log = transforms.WSPLogTransform(offset=10, decades=4)
    np.testing.assert_allclose(log.apply(np.array([-1.0, 10.0, 1000.0, 1e5])), [0, 0, 0.5, 1])
    spec = {"neg": 0, "width": -10, "pos": 5, "maxRange": 1e6}
    values = flow.biexponential(np.array([-100, 0, 100, 1e3, 1e6]), spec)
    assert np.all(np.diff(values) > 0)
    assert 0 < values[1] < values[3] < 1
    assert values[-1] == pytest.approx(1)


@pytest.mark.parametrize("event_count", [1, 2, 3, 4])
def test_raw_export_verification_detects_compensation(event_count):
    channels = {i + 1: {"pnn": c, "pns": c} for i, c in enumerate(("FSC-A", "FSC-H", "SSC-A", "APC"))}
    raw = np.array([[10, 7, 9, 100], [20, 9, 8, 200], [30, 13, 17, 300], [40, 19, 27, 400]])[:event_count]
    selected = list(range(event_count))[::-1]
    frame = pd.DataFrame(raw[selected], columns=[c["pns"] for c in channels.values()])
    indices, record = flow.verify_raw_export(frame, raw, channels)
    assert indices.tolist() == selected
    assert record["matched_raw_events"] == event_count
    frame["APC"] += 2
    with pytest.raises(ValueError, match="do not match raw"):
        flow.verify_raw_export(frame, raw, channels)


@pytest.fixture
def sorting_display(tmp_path):
    path = tmp_path / "sorting_display.json"
    path.write_text(
        json.dumps(
            {
                "x_ticks": [0.1, 0.4, 0.6, 0.8, 0.995],
                "y_ticks": [0.11, 0.4, 0.6, 0.8, 0.995],
                "gates": [
                    {"label": "0.5%", "vertices": [[0.4, 0.95], [0.975, 0.95], [0.975, 0.65], [0.4, 0.65], [0.4, 0.95]]}
                ],
            }
        )
    )
    return path


@pytest.fixture
def sorting_workspace_record():
    return {
        "transforms": {
            "FL1-A": {"type": "biex", "neg": 0, "width": -10, "pos": 5, "maxRange": 1e6},
            "FL10-A": {"type": "log", "offset": 10, "decades": 4},
        },
    }


def test_biexponential_registration_hits_original_ticks_without_changing_density(
    sorting_display, sorting_workspace_record
):
    values = np.logspace(0, 6, 200)
    gfp_spec = sorting_workspace_record["transforms"]["FL1-A"]
    events = pd.DataFrame(
        {
            "gfp_display": flow.biexponential(values, gfp_spec),
            "apc_display": transforms.WSPLogTransform(offset=10, decades=4).apply(values),
            "in_apc_display": (values >= 10) & (values <= 1e5),
        }
    )
    config = {"contour_bins": 64, "contour_gaussian_sigma_bins": 1.0, "contour_enclosed_fractions": [0.1, 0.5, 0.9]}
    contour = flow.contour_density(events, config)
    before = tuple(array.copy() for array in contour)
    registered = flow_display.calibrated_contour(contour, sorting_workspace_record, sorting_display)
    assert registered["density"] is contour[1]
    assert registered["levels"] is contour[2]
    assert registered["outliers"].shape == contour[3].shape
    for expected, actual in zip(before, contour, strict=True):
        np.testing.assert_array_equal(actual, expected)
    anchors = 10.0 ** np.array([0, 3, 4, 5, 6])
    anchor_gfp = flow.biexponential(anchors, gfp_spec)
    anchor_apc = np.log10(anchors / 10) / 4
    contour = (*contour[:3], np.column_stack((anchor_gfp, anchor_apc)))
    registered = flow_display.calibrated_contour(contour, sorting_workspace_record, sorting_display)
    np.testing.assert_allclose(registered["outliers"][:, 0], registered["x_ticks"])
    np.testing.assert_allclose(registered["outliers"][:, 1], registered["y_ticks"])
    assert np.all(np.diff(registered["x"]) > 0)
    assert np.all(np.diff(registered["y"]) > 0)
    repeated = flow.contour_density(events, config)
    for expected, actual in zip(before, repeated, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert (
        registered["calibration"]["source_apc_logarithmic_display"] == sorting_workspace_record["transforms"]["FL10-A"]
    )


def test_calibrated_display_keeps_empty_outliers_empty(sorting_display, sorting_workspace_record):
    centres = np.linspace(0.01, 0.99, 4)
    contour = centres, np.ones((4, 4)), np.array([0.5]), np.empty((0, 2))
    registered = flow_display.calibrated_contour(contour, sorting_workspace_record, sorting_display)
    assert registered["outliers"].shape == (0, 2)
    assert registered["density"] is contour[1]
