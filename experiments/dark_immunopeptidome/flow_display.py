"""Apply recorded display calibration and gate coordinates to measured flow events."""

import json
from pathlib import Path

import numpy as np
from flowkit import transforms
from scipy.interpolate import PchipInterpolator

ARTWORK_POWERS = (0, 3, 4, 5, 6)


def _base_biexponential(spec: dict) -> transforms.WSPBiexTransform:
    return transforms.WSPBiexTransform(
        negative=spec["neg"], width=spec["width"], positive=spec["pos"], max_value=spec["maxRange"]
    )


def _display_coordinates(values: np.ndarray, transform: transforms.WSPBiexTransform, ticks: list) -> np.ndarray:
    anchors = transform.apply(np.power(10.0, ARTWORK_POWERS))
    calibration = PchipInterpolator(anchors, ticks, extrapolate=True)
    result = calibration(transform.apply(values))
    assert result.shape == values.shape
    assert np.all(np.isfinite(result))
    return result


def calibrated_contour(contour: tuple, workspace_record: dict, artwork_path: Path) -> dict:
    """Re-register an existing contour calculation on calibrated biexponential display axes."""
    centres, density, levels, outliers = contour
    assert density.shape == (len(centres), len(centres))
    assert outliers.ndim == 2
    assert outliers.shape[1] == 2
    artwork = json.loads(artwork_path.read_text())
    gfp_spec = workspace_record["transforms"]["FL1-A"]
    apc_spec = workspace_record["transforms"]["FL10-A"]
    if gfp_spec["type"] != "biex" or apc_spec["type"] != "log":
        raise ValueError("Sorting calibration requires the recorded GFP biexponential and APC logarithmic displays")
    transform = _base_biexponential(gfp_spec)
    maximum = transform.apply(np.array([gfp_spec["maxRange"]]))[0]
    raw_gfp = transform.inverse(centres * maximum)
    raw_apc = apc_spec["offset"] * np.power(10.0, centres * apc_spec["decades"])
    raw_outliers = np.column_stack(
        (
            transform.inverse(outliers[:, 0] * maximum),
            apc_spec["offset"] * np.power(10.0, outliers[:, 1] * apc_spec["decades"]),
        )
    )
    calibrated_outliers = np.column_stack(
        (
            _display_coordinates(raw_outliers[:, 0], transform, artwork["x_ticks"]),
            _display_coordinates(raw_outliers[:, 1], transform, artwork["y_ticks"]),
        )
    )
    return {
        "x": _display_coordinates(raw_gfp, transform, artwork["x_ticks"]),
        "y": _display_coordinates(raw_apc, transform, artwork["y_ticks"]),
        "density": density,
        "levels": levels,
        "outliers": calibrated_outliers,
        "x_ticks": np.array(artwork["x_ticks"]),
        "y_ticks": np.array(artwork["y_ticks"]),
        "tick_labels": [
            f"10{str(power).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}" for power in ARTWORK_POWERS
        ],
        "gates": artwork["gates"],
    }
