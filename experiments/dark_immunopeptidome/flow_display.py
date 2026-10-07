"""Calibrate display coordinates and restore vector gates from the original artwork."""

import hashlib
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pymupdf
from flowkit import transforms
from scipy.interpolate import PchipInterpolator

ARTWORK_POWERS = (0, 3, 4, 5, 6)
GATE_LABELS = ("0.5%", "2%", "10%", "20%")


def _rectangles(drawings: list[dict]) -> list[tuple[int, pymupdf.Rect]]:
    return [
        (index, drawing["items"][0][1])
        for index, drawing in enumerate(drawings)
        if drawing["type"] == "s" and len(drawing["items"]) == 1 and drawing["items"][0][0] == "re"
    ]


def _gate_rectangles(rectangles: list[tuple[int, pymupdf.Rect]], spans: list[dict]) -> list:
    labels = [span for span in spans if span["text"] in ("Bin1", "Bin2", "Bin3", "Bin4")]
    if len(labels) != len(GATE_LABELS) or len({label["text"] for label in labels}) != len(GATE_LABELS):
        raise ValueError("Sorting artwork must contain one label for each of Bin1 through Bin4")
    label_bounds = pymupdf.Rect(labels[0]["bbox"])
    for label in labels[1:]:
        label_bounds.include_rect(label["bbox"])
    groups = defaultdict(list)
    for index, rectangle in rectangles:
        if rectangle.x1 < label_bounds.x0 and label_bounds.y0 <= rectangle.y0 <= rectangle.y1 <= label_bounds.y1:
            groups[round(rectangle.x0, 3), round(rectangle.x1, 3)].append((index, rectangle))
    candidates = [group for group in groups.values() if len(group) == len(GATE_LABELS)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one group of four original gate outlines, found {len(candidates)}")
    ordered = sorted(candidates[0], key=lambda pair: pair[1].y0)
    for (_, upper), (_, lower) in pairwise(ordered):
        if not np.isclose(upper.y1, lower.y0, rtol=0, atol=0.01):
            raise ValueError("Original sorting gate outlines are not contiguous")
    return ordered


def _frame(rectangles: list[tuple[int, pymupdf.Rect]], gates: list) -> tuple[int, pymupdf.Rect]:
    bounds = pymupdf.Rect(gates[0][1])
    for _, gate in gates[1:]:
        bounds.include_rect(gate)
    candidates = [(index, rectangle) for index, rectangle in rectangles if rectangle.contains(bounds)]
    if not candidates:
        raise ValueError("No artwork data frame surrounds the original gates")
    index, frame = min(candidates, key=lambda pair: pair[1].get_area())
    if frame.width <= bounds.width or frame.height <= bounds.height:
        raise ValueError("The sorting data frame must extend beyond the gate outlines")
    return index, frame


def _major_ticks(drawings: list[dict], frame: pymupdf.Rect, axis: str) -> np.ndarray:
    candidates = []
    tolerance = max(frame.width, frame.height) * 1e-4
    for drawing in drawings:
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            start, end = item[1:]
            if axis == "x":
                on_frame = abs(start.y - frame.y1) < tolerance and frame.x0 <= start.x <= frame.x1
                outward = abs(start.x - end.x) < tolerance and end.y > start.y
                length, coordinate = end.y - start.y, start.x
            else:
                on_frame = abs(start.x - frame.x0) < tolerance and frame.y0 <= start.y <= frame.y1
                outward = abs(start.y - end.y) < tolerance and end.x < start.x
                length, coordinate = start.x - end.x, start.y
            if on_frame and outward:
                candidates.append((length, coordinate))
    if not candidates:
        raise ValueError(f"No {axis}-axis tick vectors in sorting artwork")
    major_length = max(length for length, _ in candidates)
    return np.unique([coordinate for length, coordinate in candidates if abs(length - major_length) < tolerance])


def _tick_label(span: dict, spans: list[dict], frame: pymupdf.Rect, axis: str) -> tuple[int, float] | None:
    bounds = pymupdf.Rect(span["bbox"])
    if span["text"] != "10":
        return None
    if axis == "x":
        on_axis = frame.y1 <= bounds.y0 <= frame.y1 + bounds.height
    else:
        on_axis = frame.x0 - 2 * bounds.width <= bounds.x1 <= frame.x0
    if not on_axis:
        return None
    exponents = [
        other
        for other in spans
        if other["text"] in {str(power) for power in ARTWORK_POWERS}
        and abs(other["bbox"][0] - bounds.x1) < span["size"] / 4
        and abs(other["origin"][1] - span["origin"][1]) < span["size"]
        and other["size"] < span["size"]
    ]
    if len(exponents) != 1:
        return None
    exponent = exponents[0]
    if axis == "x":
        centre = (bounds.x0 + exponent["bbox"][2]) / 2
        inside = frame.x0 <= centre <= frame.x1
    else:
        centre = (bounds.y0 + bounds.y1) / 2
        inside = frame.y0 <= centre <= frame.y1
    return (int(exponent["text"]), centre) if inside else None


def _tick_positions(drawings: list[dict], spans: list[dict], frame: pymupdf.Rect, axis: str) -> np.ndarray:
    major_ticks = _major_ticks(drawings, frame, axis)
    positions = {}
    for span in spans:
        labelled = _tick_label(span, spans, frame, axis)
        if labelled is None:
            continue
        power, centre = labelled
        tick = major_ticks[np.abs(major_ticks - centre).argmin()]
        if power in positions:
            raise ValueError(f"Ambiguous artwork tick label 10^{power} on {axis} axis")
        positions[power] = (tick - frame.x0) / frame.width if axis == "x" else (frame.y1 - tick) / frame.height
    if set(positions) != set(ARTWORK_POWERS):
        raise ValueError(f"Missing sorting artwork tick labels on {axis} axis: {positions}")
    coordinates = np.array([positions[power] for power in ARTWORK_POWERS])
    if not np.all(np.diff(coordinates) > 0):
        raise ValueError(f"Artwork {axis}-axis ticks must increase strictly")
    return coordinates


def read_sorting_artwork(artwork_path: Path) -> dict:
    """Extract original gate outlines and labelled tick vectors without inferring sorter thresholds.

    Parameters
    ----------
    artwork_path : pathlib.Path
        Original main-figure PDF containing the sorting inset and Bin1 through Bin4 labels.

    Returns
    -------
    dict
        Source identity, PDF coordinates, normalized gate vertices and labelled tick positions.
        Gate percentages are display annotations; numerical sorting thresholds are not recovered.
    """
    with pymupdf.open(artwork_path) as document:
        if len(document) != 1:
            raise ValueError("Sorting artwork must have one page")
        page = document[0]
        drawings = page.get_drawings()
        spans = [
            span
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line["spans"]
        ]
    rectangles = _rectangles(drawings)
    gates = _gate_rectangles(rectangles, spans)
    frame_index, frame = _frame(rectangles, gates)
    outlines = []
    for ordinal, ((index, rectangle), label) in enumerate(zip(gates, GATE_LABELS, strict=True)):
        points = np.array(
            [
                [rectangle.x0, rectangle.y0],
                [rectangle.x1, rectangle.y0],
                [rectangle.x1, rectangle.y1],
                [rectangle.x0, rectangle.y1],
                [rectangle.x0, rectangle.y0],
            ]
        )
        normalized = np.column_stack(
            ((points[:, 0] - frame.x0) / frame.width, (frame.y1 - points[:, 1]) / frame.height)
        )
        assert np.all((normalized >= 0) & (normalized <= 1))
        assert np.array_equal(normalized[0], normalized[-1])
        outlines.append(
            {
                "label": label,
                "original_label": f"Bin{len(GATE_LABELS) - ordinal}",
                "drawing_index": index,
                "source_points_pdf_pt": points.tolist(),
                "vertices": normalized.tolist(),
            }
        )
    return {
        "source": str(artwork_path.resolve()),
        "source_sha256": hashlib.sha256(artwork_path.read_bytes()).hexdigest(),
        "source_page": 0,
        "frame_drawing_index": frame_index,
        "frame_pdf_pt": list(frame),
        "tick_powers": list(ARTWORK_POWERS),
        "x_ticks": _tick_positions(drawings, spans, frame, "x").tolist(),
        "y_ticks": _tick_positions(drawings, spans, frame, "y").tolist(),
        "gates": outlines,
        "gate_geometry": "Original vector outlines normalized to the original data frame",
        "sorter_thresholds": "Numerical sorter thresholds were not recovered",
    }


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
    """Re-register an existing contour calculation on calibrated biexponential display axes.

    Parameters
    ----------
    contour : tuple
        Existing bin centres, density, contour levels and outliers from ``flow.contour_density``.
    workspace_record : dict
        Recorded workspace transformations for the same exported population.
    artwork_path : pathlib.Path
        Original main-figure PDF from which the display ticks and vector gates are read.

    Returns
    -------
    dict
        Calibrated grid vectors, original density and levels, transformed outliers, axis ticks,
        closed gate vertices and display provenance. Compensation, event membership, density
        values, enclosed probability levels and histogram calculations remain unchanged.
    """
    centres, density, levels, outliers = contour
    assert density.shape == (len(centres), len(centres))
    assert outliers.ndim == 2
    assert outliers.shape[1] == 2
    artwork = read_sorting_artwork(artwork_path)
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
        "calibration": {
            **artwork,
            "base_biexponential": {key: gfp_spec[key] for key in ("neg", "width", "pos", "maxRange")},
            "calibration_method": "Monotone cubic registration of the workspace GFP biexponential lookup table to original labelled ticks, separately on both axes",
            "anchor_intensities": np.power(10.0, ARTWORK_POWERS).tolist(),
            "source_apc_logarithmic_display": apc_spec,
            "scope": "Display coordinates only; compensated events, probability contours and histogram processing are unchanged",
        },
    }
