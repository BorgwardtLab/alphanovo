"""Reproduce cytometry displays from exported populations and their FlowJo workspace."""

import json
import re
from pathlib import Path

import flowio
import numpy as np
import pandas as pd
from flowkit import transforms
from loguru import logger
from lxml import etree
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

NS = {
    "t": "http://www.isac-net.org/std/Gating-ML/v2.0/transformations",
    "d": "http://www.isac-net.org/std/Gating-ML/v2.0/datatypes",
}


def compensate(events: np.ndarray, spillover: np.ndarray) -> np.ndarray:
    """Undo spillover once, with events in the matrix's channel order.

    Parameters
    ----------
    events : numpy.ndarray
        Raw event-by-channel intensities.
    spillover : numpy.ndarray
        Acquisition spillover matrix, with source channels in rows.

    Returns
    -------
    numpy.ndarray
        Compensated intensities; negative values are retained.
    """
    return np.linalg.solve(spillover.T, events.T).T


def workspace_sample(workspace: Path, sample_id: str, population: str) -> dict:
    """Read the selected population count, transformations and acquisition compensation.

    Parameters
    ----------
    workspace : pathlib.Path
        Original FlowJo workspace.
    sample_id : str
        Workspace sample identifier.
    population : str
        Exact name of the exported population.

    Returns
    -------
    dict
        Recorded settings, including channel names and ancestry counts.
    """
    root = etree.parse(str(workspace), etree.XMLParser(resolve_entities=False))
    samples = [s for s in root.findall("./SampleList/Sample") if s.find("DataSet").get("sampleID") == sample_id]
    if len(samples) != 1:
        raise ValueError(f"Expected one workspace sample {sample_id}, found {len(samples)}")
    sample = samples[0]
    populations = {p.get("name"): int(p.get("count")) for p in sample.findall(".//Population")}
    keywords = {k.get("name"): k.get("value") for k in sample.findall("./Keywords/Keyword")}
    transform_specs = {}
    for node in sample.find("Transformations"):
        channel = node.find("d:parameter", NS).get(f"{{{NS['d']}}}name")
        transform_specs[channel] = {
            "type": etree.QName(node).localname,
            **{etree.QName(k).localname: float(v) for k, v in node.attrib.items()},
        }
    matrix = sample.find("t:spilloverMatrix", NS)
    if matrix is None:
        parts = keywords["$SPILLOVER"].split(",")
        n = int(parts[0])
        channels = parts[1 : n + 1]
        spillover = np.array(parts[n + 1 :], dtype=float).reshape(n, n)
    else:
        channels = [p.get(f"{{{NS['d']}}}name") for p in matrix.findall("./d:parameters/d:parameter", NS)]
        spillover = np.array(
            [[float(c.get(f"{{{NS['t']}}}value")) for c in row] for row in matrix.findall("t:spillover", NS)]
        )
    return {
        "sample_id": sample_id,
        "name": sample.find("SampleNode").get("name"),
        "workspace_uri": sample.find("DataSet").get("uri"),
        "population": population,
        "population_counts": populations,
        "gated_cells": populations[population],
        "raw_cells": int(sample.find("SampleNode").get("count")),
        "instrument": keywords["$CYT"],
        "transforms": transform_specs,
        "spillover_channels": channels,
        "spillover": spillover.tolist(),
    }


def biexponential(values: np.ndarray, spec: dict) -> np.ndarray:
    """Apply the FlowJo lookup-table biexponential transform in display coordinates.

    Parameters
    ----------
    values : numpy.ndarray
        Compensated fluorescence values.
    spec : dict
        Workspace biexponential attributes.

    Returns
    -------
    numpy.ndarray
        Display coordinates, with the full lookup range normalized to one.
    """
    transform = transforms.WSPBiexTransform(
        negative=spec["neg"], width=spec["width"], positive=spec["pos"], max_value=spec["maxRange"]
    )
    return transform.apply(values) / transform.apply(np.array([spec["maxRange"]]))[0]


def histogram(values: np.ndarray, spec: dict, bins: int) -> tuple[pd.DataFrame, dict]:
    """Bin the recorded logarithmic display and account for every exported event.

    Parameters
    ----------
    values : numpy.ndarray
        Compensated intensities, including negative values.
    spec : dict
        FlowJo logarithmic offset and decades.
    bins : int
        Uniform bins in transformed coordinates.

    Returns
    -------
    tuple of pandas.DataFrame and dict
        Raw bin counts, peak-normalized heights and event accounting. Underflow
        and overflow are counted separately, never clipped into the edge bins.
    """
    low = spec["offset"]
    high = low * 10 ** spec["decades"]
    finite = np.isfinite(values)
    shown = finite & (values >= low) & (values <= high)
    transform = transforms.WSPLogTransform(offset=low, decades=spec["decades"])
    counts, edges = np.histogram(transform.apply(values[shown]), bins=np.linspace(0, 1, bins + 1))
    if not counts.any():
        raise ValueError("No exported events fall within the recorded logarithmic display")
    accounting = {
        "gated_cells": len(values),
        "displayed_cells": int(counts.sum()),
        "below_display": int((finite & (values < low)).sum()),
        "above_display": int((finite & (values > high)).sum()),
        "nonfinite": int((~finite).sum()),
        "nonpositive": int((finite & (values <= 0)).sum()),
        "display_min": low,
        "display_max": high,
    }
    return pd.DataFrame(
        {"left": edges[:-1], "right": edges[1:], "count": counts, "height": counts / counts.max()}
    ), accounting


def smooth_histogram(bins: pd.DataFrame, decades: float, sigma_decades: float) -> pd.DataFrame:
    """Smooth in log intensity while preserving raw bins and their event accounting.

    Parameters
    ----------
    bins : pandas.DataFrame
        Equal-width transformed bins returned by :func:`histogram`.
    decades : float
        Number of log10 intensity decades in the display.
    sigma_decades : float
        Gaussian standard deviation in log10 intensity units.

    Returns
    -------
    pandas.DataFrame
        Original bins plus smoothed counts and independently peak-normalized
        heights. Reflection at display boundaries preserves the in-range total;
        out-of-range events never contribute to the displayed density.
    """
    if decades <= 0 or sigma_decades <= 0:
        raise ValueError("Display decades and smoothing bandwidth must be positive")
    smoothed = gaussian_filter1d(
        bins["count"].to_numpy(dtype=float), sigma_decades * len(bins) / decades, mode="reflect", truncate=4.0
    )
    return bins.assign(smoothed_count=smoothed, smoothed_height=smoothed / smoothed.max())


def verify_raw_export(exported: pd.DataFrame, raw: np.ndarray, channels: dict) -> tuple[np.ndarray, dict]:
    """Match exported events to raw FCS events using their scatter measurements.

    Parameters
    ----------
    exported : pandas.DataFrame
        Untransformed gated CSV values.
    raw : numpy.ndarray
        FCS events in acquisition channel order.
    channels : dict
        FlowIO channel metadata.

    Returns
    -------
    tuple of numpy.ndarray and dict
        Raw event indices in CSV order and fluorescence residuals. All exported
        events must match within the decimal precision of FlowJo CSV exports.
    """
    normalized = {re.sub(r"\W", "", c).lower(): c for c in exported.columns}
    columns = {
        i - 1: normalized[re.sub(r"\W", "", c["pns"] or c["pnn"]).lower()]
        for i, c in channels.items()
        if re.sub(r"\W", "", c["pns"] or c["pnn"]).lower() in normalized
    }
    scatter = [i - 1 for i, c in channels.items() if c["pnn"] in ("FSC-A", "FSC-H", "SSC-A")]
    scatter_values = exported[[columns[i] for i in scatter]].to_numpy()
    tree = cKDTree(raw[:, scatter])
    neighbours = range(1, min(4, len(raw)) + 1)
    _, indices = tree.query(scatter_values, k=list(neighbours), workers=1)
    checked = [i for i in columns if channels[i + 1]["pnn"].upper() != "TIME"]
    observed = exported[[columns[i] for i in checked]].to_numpy()
    candidates = raw[indices][:, :, checked]
    # FlowJo exports six significant digits; retain a floor for rounded low signals.
    tolerance = np.maximum(0.011, np.abs(candidates) * 5.1e-6)
    errors = np.max(np.abs(candidates - observed[:, None, :]) / tolerance, axis=2)
    best = errors.argmin(axis=1)
    error = errors[np.arange(len(exported)), best]
    if np.any(error > 1):
        raise ValueError(f"{int((error > 1).sum())} CSV events do not match raw FCS values at export precision")
    matched = indices[np.arange(len(exported)), best]
    if len(np.unique(matched)) != len(matched):
        raise ValueError("CSV-to-FCS event matching is not one-to-one")
    return matched, {"max_export_rounding_ratio": float(error.max()), "matched_raw_events": len(matched)}


def load_events(input_dir: Path, config_path: Path, output_dir: Path) -> tuple[dict, pd.DataFrame, list[dict]]:  # noqa: PLR0915
    """Validate, compensate and transform every explicitly mapped CSV population.

    Parameters
    ----------
    input_dir : pathlib.Path
        Original Dropbox directory.
    config_path : pathlib.Path
        Sample mapping and display settings.
    output_dir : pathlib.Path
        Destination for derived events, histograms and processing records.

    Returns
    -------
    tuple of dict, pandas.DataFrame and list of dict
        Events by sample identifier, histogram rows and processing records.
    """
    config = json.loads(config_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    events_by_id, curves, records = {}, [], []
    for sample in config["samples"]:
        sid = sample["sample_id"]
        spec = workspace_sample(input_dir / config["workspace"], sid, sample["population"])
        exported = pd.read_csv(input_dir / sample["csv"])
        if len(exported) != spec["gated_cells"]:
            raise ValueError(f"CSV and workspace counts differ for {sid}")
        fcs = flowio.FlowData(str(input_dir / sample["fcs"]))
        raw = np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count)
        if fcs.event_count != spec["raw_cells"]:
            raise ValueError(f"FCS and workspace raw counts differ for {sid}")
        spill_keyword = "spill" if "spill" in fcs.text else "spillover"
        fcs_spill = fcs.text[spill_keyword].split(",")
        channel_count = int(fcs_spill[0])
        if fcs_spill[1 : channel_count + 1] != spec["spillover_channels"]:
            raise ValueError(f"FCS and workspace spillover channel order differs for {sid}")
        fcs_matrix = np.array(fcs_spill[channel_count + 1 :], dtype=float).reshape(channel_count, channel_count)
        if not np.allclose(fcs_matrix, spec["spillover"], rtol=1e-8, atol=1e-10):
            raise ValueError(f"FCS and workspace spillover coefficients differ for {sid}")
        indices, verification = verify_raw_export(exported, raw, fcs.channels)
        channel_index = {c["pnn"]: i - 1 for i, c in fcs.channels.items()}
        spill_channels = spec["spillover_channels"]
        column_indices = [channel_index[c] for c in spill_channels]
        names = [fcs.channels[i + 1]["pns"] or fcs.channels[i + 1]["pnn"] for i in column_indices]
        lookup = {re.sub(r"\W", "", c).lower(): c for c in exported.columns}
        names = [lookup[re.sub(r"\W", "", c).lower()] for c in names]
        if sample["csv_values"] != "raw":
            raise ValueError(
                "This workflow requires verified raw CSV exports; compensated exports need explicit handling"
            )
        compensated = compensate(exported[names].to_numpy(), np.array(spec["spillover"]))
        apc = "FL9-A" if sample["panel"] == "i" else "FL10-A"
        intensities = compensated[:, spill_channels.index(apc)]
        frame = pd.DataFrame({"raw_event_index": indices, "apc_compensated": intensities})
        transform = spec["transforms"][apc]
        bins, accounting = histogram(intensities, transform, config["histogram_bins"])
        bins = smooth_histogram(bins, transform["decades"], config["histogram_smoothing_sigma_decades"])
        frame["apc_display"] = transforms.WSPLogTransform(transform["offset"], transform["decades"]).apply(intensities)
        frame["in_apc_display"] = (intensities >= accounting["display_min"]) & (
            intensities <= accounting["display_max"]
        )
        if sample["panel"] == "e":
            frame["gfp_compensated"] = compensated[:, spill_channels.index("FL1-A")]
            frame["gfp_display"] = biexponential(frame.gfp_compensated.to_numpy(), spec["transforms"]["FL1-A"])
        frame.to_parquet(output_dir / f"sample_{sid}_events.parquet", index=False)
        events_by_id[sid] = frame
        bins = bins.assign(
            sample_id=sid, panel=sample["panel"], condition=sample["condition"], replicate=sample["replicate"]
        )
        curves.append(bins)
        record = {
            **spec,
            **sample,
            **verification,
            **accounting,
            "compensation_applications": 1,
            "histogram_smoothing_sigma_decades": config["histogram_smoothing_sigma_decades"],
            "histogram_smoothing_boundary": "reflect",
            "histogram_smoothing_truncate_sigma": 4.0,
            "fcs_workspace_spillover_agree": True,
        }
        records.append(record)
        logger.info(
            "Sample {}: {} gated; {} shown, {} below, {} above display",
            sid,
            len(frame),
            accounting["displayed_cells"],
            accounting["below_display"],
            accounting["above_display"],
        )
    histograms = pd.concat(curves, ignore_index=True)
    histograms.to_csv(output_dir / "histograms.csv", index=False)
    (output_dir / "processing.json").write_text(json.dumps(records, indent=2) + "\n")
    return events_by_id, histograms, records


def contour_density(events: pd.DataFrame, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate equal-probability contours and identify exterior events.

    Parameters
    ----------
    events : pandas.DataFrame
        Transformed events with an explicit logarithmic-display mask.
    config : dict
        Bin count, Gaussian bandwidth and enclosed probability fractions.

    Returns
    -------
    tuple of numpy.ndarray
        Bin centres, smoothed density, increasing contour levels and outlier coordinates.
    """
    shown = events[events.in_apc_display & events.gfp_display.between(0, 1)]
    bins = config["contour_bins"]
    density, edges, _ = np.histogram2d(shown.gfp_display, shown.apc_display, bins=bins, range=((0, 1), (0, 1)))
    density = gaussian_filter(density, config["contour_gaussian_sigma_bins"])
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    levels = np.unique([ordered[np.searchsorted(cumulative, p)] for p in config["contour_enclosed_fractions"]])
    points = shown[["gfp_display", "apc_display"]].to_numpy()
    local_density = map_coordinates(density, (points * bins - 0.5).T, order=1, mode="nearest")
    centres = (edges[:-1] + edges[1:]) / 2
    return centres, density, levels, points[local_density < levels.min()]
