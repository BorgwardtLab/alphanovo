"""Bind a portable proof that saved histogram coordinates centre the windows."""

import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from experiments.benchmark.isolation_window.reference_histograms import HistogramUnit, reference_offsets
from experiments.benchmark.isolation_window.scan_geometry import _metadata_hash, _physical_identity

MAX_TOLERANCE_TH = 1e-9
COORDINATE_COLUMNS = (
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
AUDITED_QUANTITIES = ("reference_minus_input", "window_lower_edge", "window_upper_edge")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _datasets(names: Sequence[str]) -> list[str]:
    names = list(names)
    if (
        not names
        or len(set(names)) != len(names)
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise ValueError("Supply unique, explicit displayed dataset identities.")
    return names


def _source_metadata(source: dict) -> pd.DataFrame:
    path = Path(source["path"])
    before = _physical_identity(path)
    portable = ("inode", "size_bytes", "mtime_ns", "ctime_ns")
    if any(before[name] != source["physical_identity"][name] for name in portable):
        raise ValueError(f"Original HDF identity differs from the selection receipt: {path}")
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        columns = {}
        for name in source["metadata_columns"]:
            values = group[name][:]
            if values.ndim != 1 or len(values) != source["n_spectra"]:
                raise ValueError(f"Invalid original spectrum metadata shape: {path}:{name}")
            columns[name] = [value.decode("utf-8") if isinstance(value, bytes) else value.item() for value in values]
    if _physical_identity(path) != before:
        raise RuntimeError(f"Original HDF changed during coordinate audit: {path}")
    if _metadata_hash(columns) != source["metadata_sha256"]:
        raise ValueError(f"Original precursor metadata differs from the selection receipt: {path}")
    return pd.DataFrame(columns)


def _histogram_counts(histogram: pd.DataFrame, dataset: str) -> int:
    reference = histogram.loc[histogram.dataset.eq(dataset) & histogram.quantity.eq("reference_minus_input")]
    denominators = reference.n_spectra.unique()
    if reference.empty or len(denominators) != 1 or reference["count"].sum() != denominators[0]:
        raise ValueError(f"Histogram must retain the complete reference-spectrum population: {dataset}")
    return int(denominators[0])


def _histogram_bins(histogram: pd.DataFrame, dataset: str, quantity: str) -> tuple[np.ndarray, np.ndarray]:
    distribution = histogram.loc[histogram.dataset.eq(dataset) & histogram.quantity.eq(quantity)].sort_values(
        "bin_left"
    )
    if distribution.empty:
        raise ValueError(f"Missing source histogram distribution: {dataset}:{quantity}")
    values = distribution[["bin_left", "bin_right", "count", "n_spectra"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Histogram bins and spectrum counts must be finite: {dataset}:{quantity}")
    left, right, counts, totals = values.T
    if (right <= left).any() or not np.array_equal(right[:-1], left[1:]):
        raise ValueError(f"Histogram requires contiguous, nonoverlapping bins: {dataset}:{quantity}")
    n_spectra = _histogram_counts(histogram, dataset)
    if (
        (counts < 0).any()
        or not np.equal(counts, np.floor(counts)).all()
        or not np.equal(totals, n_spectra).all()
        or counts.sum() != n_spectra
    ):
        raise ValueError(f"Histogram must retain the complete reference-spectrum population: {dataset}:{quantity}")
    edges = np.concatenate((left, right[-1:]))
    assert len(edges) == len(counts) + 1
    assert np.all(np.diff(edges) > 0)
    return edges, counts.astype(np.int64)


def _validate_source_histograms(histogram: pd.DataFrame, dataset: str, frame: pd.DataFrame) -> None:
    offsets = reference_offsets(frame.assign(dataset=dataset), precursor_mass_tol=0.0, unit=HistogramUnit.th)
    shared_edges = None
    for quantity in AUDITED_QUANTITIES:
        edges, counts = _histogram_bins(histogram, dataset, quantity)
        if shared_edges is not None and not np.array_equal(edges, shared_edges):
            raise ValueError(f"Source histogram distributions require common bin edges: {dataset}")
        expected, _ = np.histogram(offsets[quantity].to_numpy(), bins=edges)
        if not np.array_equal(counts, expected) or expected.sum() != len(frame):
            raise ValueError(f"Histogram counts differ from original source coordinates in Th: {dataset}:{quantity}")
        shared_edges = edges
    assert shared_edges is not None
    assert len(offsets) == len(frame)


def _validate_tolerance(tolerance: float) -> None:
    if not np.isfinite(tolerance) or not 0 < tolerance <= MAX_TOLERANCE_TH:
        raise ValueError("Coordinate equivalence tolerance must be positive and at most 1e-9 Th.")


def export_coordinate_audit(
    selection_path: Path,
    histogram_path: Path,
    datasets: Sequence[str],
    output_path: Path,
    *,
    tolerance_th: float = MAX_TOLERANCE_TH,
) -> dict:
    """Save metadata evidence for relabelling the unchanged histogram coordinate.

    Parameters
    ----------
    selection_path : pathlib.Path
        Original ``selection.json`` binding each source HDF's scalar metadata.
    histogram_path : pathlib.Path
        Saved Th histogram CSV, retaining full source-spectrum denominators.
    datasets : sequence of str
        Ordered dataset identities included in the figure.
    output_path : pathlib.Path
        Fresh audit JSON destination outside the source HDF directories.
    tolerance_th : float, default=1e-9
        Maximum absolute difference between the historical model input and the
        midpoint of the recorded isolation bounds. Cannot exceed 1e-9 Th.

    Returns
    -------
    dict
        Portable audit binding the exact histogram, selection and displayed
        datasets, with per-dataset measured coordinate differences. The saved
        histogram counts and boundaries remain unchanged.
    """
    names = _datasets(datasets)
    _validate_tolerance(tolerance_th)
    selection_bytes = selection_path.read_bytes()
    histogram_bytes = histogram_path.read_bytes()
    selection = json.loads(selection_bytes)
    histogram = pd.read_csv(io.BytesIO(histogram_bytes), float_precision="round_trip")
    sources = {source["dataset"]: source for source in selection["sources"]}
    if len(sources) != len(selection["sources"]) or not set(names).issubset(sources):
        raise ValueError("Every displayed dataset requires one original HDF identity in selection.json.")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Coordinate audit already exists: {output_path}")
    destination = output_path.resolve()
    if destination in {selection_path.resolve(), histogram_path.resolve()} or any(
        destination.is_relative_to(Path(source["path"]).resolve().parent) for source in sources.values()
    ):
        raise ValueError("Coordinate audit output must be outside the read-only source inputs.")
    measurements = []
    for dataset in names:
        source = sources[dataset]
        frame = _source_metadata(source)
        n_spectra = _histogram_counts(histogram, dataset)
        if n_spectra != source["n_spectra"] or n_spectra != selection["dataset_spectrum_counts"][dataset]:
            raise ValueError(f"Histogram and original HDF spectrum populations disagree: {dataset}")
        values = frame.loc[:, list(COORDINATE_COLUMNS)].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values[:, :2] <= 0).any() or (values[:, 2:] < 0).any():
            raise ValueError(f"Require finite acquisition precursors and complete recorded windows: {dataset}")
        observed, target, lower, upper = values.T
        midpoint = target + (upper - lower) / 2
        difference = observed - midpoint
        maximum = float(np.max(np.abs(difference)))
        if maximum > tolerance_th:
            raise ValueError(f"Saved histogram coordinate is not centred on the recorded window midpoint: {dataset}")
        _validate_source_histograms(histogram, dataset, frame)
        measurements.append(
            {
                "dataset": dataset,
                "n_spectra": n_spectra,
                "source_metadata_sha256": source["metadata_sha256"],
                "max_abs_input_minus_target_th": float(np.max(np.abs(observed - target))),
                "max_abs_lower_minus_upper_offset_th": float(np.max(np.abs(lower - upper))),
                "max_abs_input_minus_window_midpoint_th": maximum,
                "min_input_minus_window_midpoint_th": float(difference.min()),
                "max_input_minus_window_midpoint_th": float(difference.max()),
            }
        )
    report = {
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "histogram_sha256": hashlib.sha256(histogram_bytes).hexdigest(),
        "datasets": names,
        "histogram_quantities": list(AUDITED_QUANTITIES),
        "tolerance_th": tolerance_th,
        "midpoint_definition": "isolation_window_target_mz + (isolation_window_upper_offset - isolation_window_lower_offset) / 2",
        "saved_coordinate": "reference theoretical m/z - historical model-input m/z",
        "display_coordinate": "reference theoretical m/z - recorded isolation-window midpoint",
        "numerical_rebinning": False,
        "measurements": measurements,
    }
    if selection_path.read_bytes() != selection_bytes or histogram_path.read_bytes() != histogram_bytes:
        raise RuntimeError("Saved selection or histogram changed during the coordinate audit.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def load_coordinate_audit(
    audit_path: Path, selection_path: Path, histogram_path: Path, datasets: Sequence[str]
) -> dict:
    """Verify a saved coordinate audit without accessing the original HDFs.

    Parameters
    ----------
    audit_path, selection_path, histogram_path : pathlib.Path
        Portable coordinate audit, its original selection receipt and the exact
        saved Th histogram CSV used by the renderer.
    datasets : sequence of str
        Ordered displayed dataset identities, matching the audited population.

    Returns
    -------
    dict
        Validated coordinate audit, permitting the recorded midpoint label on the
        unchanged histograms within the explicitly measured tolerance.
    """
    report = json.loads(audit_path.read_bytes())
    if "histogram_quantities" not in report or report["histogram_quantities"] != list(AUDITED_QUANTITIES):
        raise ValueError("Regenerate the coordinate audit with original source histogram validation.")
    if report["datasets"] != _datasets(datasets):
        raise ValueError("Displayed datasets differ from the coordinate audit.")
    if report["selection_sha256"] != _sha256(selection_path) or report["histogram_sha256"] != _sha256(histogram_path):
        raise ValueError("Saved selection or histogram differs from the coordinate audit.")
    _validate_tolerance(report["tolerance_th"])
    if report["numerical_rebinning"] is not False:
        raise ValueError("The coordinate audit must preserve saved histogram boundaries and counts.")
    selection = json.loads(selection_path.read_bytes())
    sources = {source["dataset"]: source for source in selection["sources"]}
    histogram = pd.read_csv(histogram_path, float_precision="round_trip")
    if [measurement["dataset"] for measurement in report["measurements"]] != report["datasets"]:
        raise ValueError("Coordinate measurements must match every displayed dataset exactly once.")
    for measurement in report["measurements"]:
        dataset = measurement["dataset"]
        for quantity in AUDITED_QUANTITIES:
            _histogram_bins(histogram, dataset, quantity)
        if (
            measurement["source_metadata_sha256"] != sources[dataset]["metadata_sha256"]
            or measurement["n_spectra"] != sources[dataset]["n_spectra"]
            or measurement["n_spectra"] != _histogram_counts(histogram, dataset)
        ):
            raise ValueError(f"Audited spectrum population or source identity changed: {dataset}")
        maximum = measurement["max_abs_input_minus_window_midpoint_th"]
        if not np.isfinite(maximum) or not 0 <= maximum <= report["tolerance_th"]:
            raise ValueError(f"Saved histogram coordinate exceeds the audited midpoint tolerance: {dataset}")
    return report
