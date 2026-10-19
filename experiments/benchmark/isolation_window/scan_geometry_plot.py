"""Draw one measured scan inside the complete isolation-window composite."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import ConnectionPatch, Rectangle

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared import panel_style


def load_scan_example(root: Path) -> dict:
    """Verify the saved scan selection and direct RAW measurements.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing selection.json, scan_metadata.json and
        ms1_spectrum.csv from the median-selection and RAW data producers.

    Returns
    -------
    dict
        Selected spectrum, direct precursor measurement and measured MS1 points.
    """
    selection = json.loads((root / "selection.json").read_text())
    raw = json.loads((root / "scan_metadata.json").read_text())
    spectrum_path = root / "ms1_spectrum.csv"
    with spectrum_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != raw["ms1_spectrum_sha256"]:
        raise ValueError("The measured MS1 spectrum differs from its RAW extraction receipt.")
    _verify_scan_identity(selection, raw)
    mono = float(raw["monoisotopic_mz_trailer_raw"])
    if not np.isfinite(mono) or mono <= 0 or mono != raw["monoisotopic_mz_trailer"]:
        raise ValueError("The scan example requires a valid direct monoisotopic trailer value.")
    peaks = pd.read_csv(spectrum_path, float_precision="round_trip")
    values = peaks[["mz", "intensity"]].to_numpy()
    if peaks.empty or not np.isfinite(values).all() or (peaks.intensity < 0).any():
        raise ValueError("The measured MS1 spectrum requires finite masses and nonnegative intensities.")
    if (np.diff(peaks.mz) < 0).any():
        raise ValueError("Measured MS1 spectrum masses must retain their ordered acquisition coordinates.")
    assert len(peaks) == raw["ms1_exported_points"]
    assert raw["ms1_native_scan"] < raw["ms2_native_scan"]
    return {"selection": selection, "raw": raw, "peaks": peaks}


def _verify_scan_identity(selection: dict, raw: dict) -> None:
    selected = selection["selected"]
    raw_path = Path(raw["source"])
    if raw_path.stem.replace("+", "").casefold() != selected["raw_name"].replace("+", "").casefold():
        raise ValueError("The direct RAW measurement belongs to a different acquisition.")
    if selected["metadata_project_name"] not in raw_path.parts:
        raise ValueError("The direct RAW measurement belongs to a different acquisition project.")
    if raw["source_unchanged"] is not True or raw["source_sha256_before"] != raw["source_sha256_after"]:
        raise ValueError("The RAW source changed during measurement extraction.")
    if raw["ms2_native_scan"] != int(selected["source_spec_idx"]) + 1:
        raise ValueError("The direct RAW measurement belongs to a different MS2 scan.")
    if np.float32(raw["ms2_retention_time_min"]) != np.float32(selected["rt"]):
        raise ValueError("The original spectrum and measured MS2 retention times disagree.")
    if np.float32(raw["isolation_centre_mz"]) != np.float32(selected["isolation_window_target_mz"]):
        raise ValueError("The original spectrum and measured isolation centres disagree.")
    width = selected["isolation_window_lower_offset"] + selected["isolation_window_upper_offset"]
    if np.float32(raw["isolation_width_th"]) != np.float32(width):
        raise ValueError("The original spectrum and measured isolation widths disagree.")
    if raw["ms1_native_scan"] != int(raw["ms2_trailer"]["Master Scan Number:"]):
        raise ValueError("The MS1 spectrum must be the instrument-associated master scan.")


def _interval(ax: Axes, lower: float, upper: float, height: float, color: str) -> None:
    assert lower < upper
    cap = 0.045
    ax.plot(
        [lower, lower, upper, upper],
        [height - cap, height, height, height - cap],
        color=color,
        linewidth=plot_settings.linewidths["large"],
        clip_on=False,
    )


def _draw_profile(ax: Axes, example: dict, scale: float, lower: float, upper: float) -> None:
    peaks = example["peaks"]
    intensity = peaks.intensity.to_numpy() / scale
    neutral = panel_style.GT_COLOR
    if example["raw"]["ms1_is_centroid"]:
        inside = peaks.mz.between(lower, upper)
        ax.vlines(
            peaks.mz[~inside],
            0,
            intensity[~inside],
            color=neutral,
            alpha=0.35,
            linewidth=plot_settings.linewidths["medium"],
        )
        ax.vlines(peaks.mz[inside], 0, intensity[inside], color=neutral, linewidth=plot_settings.linewidths["large"])
    else:
        ax.plot(peaks.mz, intensity, color=neutral, alpha=0.35, linewidth=plot_settings.linewidths["medium"])
        (trace,) = ax.plot(peaks.mz, intensity, color=neutral, linewidth=plot_settings.linewidths["large"])
        window = Rectangle((lower, 0), upper - lower, 1.1, transform=ax.transData)
        trace.set_clip_path(window.get_path(), window.get_transform())


def _style_scan_axes(ax: Axes, limits: tuple[float, float], xlabel: str) -> None:
    small = plot_settings.font_sizes["small"]
    ax.set_xlim(*limits)
    ax.set_ylim(0, 1.85)
    ax.set_yticks([0, 1], ["0", "1"])
    ax.set_xlabel(xlabel, fontsize=small)
    ax.tick_params(labelsize=small, length=2, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(visible=False)


def draw_scan_geometry(ax: Axes, zoom: Axes, example: dict) -> dict:
    """Draw the measured MS1 profile in an isolation overview and linked zoom.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Overview axes belonging to the complete composite figure.
    zoom : matplotlib.axes.Axes
        Precursor-detail axes with the same intensity normalization and limits.
    example : dict
        Validated median-near scan and direct RAW measurements.

    Returns
    -------
    dict
        Displayed masses, interval widths and spectrum-intensity normalization.
    """
    raw, selected = example["raw"], example["selection"]["selected"]
    blue, neutral = panel_style.model_color("alphanovo"), panel_style.GT_COLOR
    small, medium = (plot_settings.font_sizes[key] for key in ("small", "medium"))
    observed, model_input = raw["monoisotopic_mz_trailer"], selected["precursor_mz_observed"]
    lower, upper = raw["isolation_lower_mz"], raw["isolation_upper_mz"]
    width = upper - lower
    half_ppm = model_input * 50e-6
    limits = lower - width / 4, upper + width / 4
    zoom_ppm = 150
    zoom_limits = model_input * (1 - zoom_ppm * 1e-6), model_input * (1 + zoom_ppm * 1e-6)
    assert limits[0] < lower < zoom_limits[0] < model_input - half_ppm
    assert model_input + half_ppm < zoom_limits[1] < upper < limits[1]
    assert ax.figure is zoom.figure
    peaks = example["peaks"].loc[example["peaks"].mz.between(*limits)]
    scale = float(peaks.intensity.max())
    assert not peaks.empty
    assert np.isfinite(scale)
    assert scale > 0
    for outside in ((limits[0], lower), (upper, limits[1])):
        ax.axvspan(*outside, ymin=0, ymax=1.1 / 1.85, color=panel_style.BACKDROP_COLOR, linewidth=0)
    ax.text((limits[0] + lower) / 2, 0.95, "Outside\nisolation", ha="center", va="top", fontsize=small, color=neutral)
    for view, view_limits, xlabel in (
        (ax, limits, "m/z"),
        (zoom, zoom_limits, "Offset from input m/z (ppm)"),
    ):
        view.axvspan(
            model_input - half_ppm,
            model_input + half_ppm,
            ymin=0,
            ymax=1.1 / 1.85,
            color=neutral,
            alpha=0.08,
            linewidth=0,
        )
        _draw_profile(view, example, scale, lower, upper)
        view.vlines(
            [model_input - half_ppm, model_input + half_ppm],
            0,
            1.30,
            color=neutral,
            linewidth=plot_settings.linewidths["emphasis"],
            linestyle="--",
        )
        _style_scan_axes(view, view_limits, xlabel)
    ax.vlines([lower, upper], 0, 1.61, color=blue, linewidth=plot_settings.linewidths["emphasis"])
    _interval(ax, lower, upper, 1.61, blue)
    _interval(ax, model_input - half_ppm, model_input + half_ppm, 1.30, neutral)
    ax.text(
        (lower + upper) / 2,
        1.67,
        f"Isolation window: {width:.2f} Th ({width / (2 * half_ppm):.1f}\N{MULTIPLICATION SIGN} the ppm span)",
        ha="center",
        va="bottom",
        fontsize=small,
        color=blue,
    )
    ax.text(
        model_input,
        1.36,
        "±50 ppm",
        ha="center",
        va="bottom",
        fontsize=small,
        color=neutral,
    )
    _interval(zoom, model_input - half_ppm, model_input + half_ppm, 1.30, neutral)
    zoom.text(
        model_input,
        1.36,
        f"±50 ppm: ±{half_ppm:.5f} Th",
        ha="center",
        va="bottom",
        fontsize=small,
    )
    zoom.set_title(f"Precursor zoom: ±{zoom_ppm} ppm", fontsize=medium, pad=small / 2)
    nearest = int(np.argmin(np.abs(peaks.mz.to_numpy() - observed)))
    measured_height = float(peaks.intensity.iloc[nearest]) / scale
    zoom.plot(
        observed,
        measured_height + 0.06,
        marker="v",
        color=neutral,
        markersize=np.sqrt(plot_settings.marker_sizes["medium"]),
        markeredgewidth=plot_settings.linewidths["small"],
    )
    zoom.annotate(
        f"Observed MS1\n{observed:.5f} m/z",
        xy=(observed, measured_height),
        xytext=(model_input + half_ppm * 1.2, 0.90),
        fontsize=small,
        ha="left",
        va="top",
        arrowprops={"arrowstyle": "-", "color": neutral, "linewidth": plot_settings.linewidths["medium"]},
    )
    ax.add_patch(
        Rectangle(
            (zoom_limits[0], 0),
            zoom_limits[1] - zoom_limits[0],
            1.1,
            facecolor="none",
            edgecolor=neutral,
            linestyle=":",
            linewidth=plot_settings.linewidths["medium"],
        )
    )
    ax.figure.add_artist(
        ConnectionPatch(
            xyA=(zoom_limits[1], 1.1),
            xyB=(zoom_limits[0], 1.1),
            coordsA="data",
            coordsB="data",
            axesA=ax,
            axesB=zoom,
            arrowstyle="->",
            linestyle=":",
            color=neutral,
            linewidth=plot_settings.linewidths["medium"],
            clip_on=False,
        )
    )
    ax.set_xticks([lower, model_input, upper], [f"{value:.5f}" for value in (lower, model_input, upper)])
    ppm_ticks = np.array([-100, -50, 0, 50, 100])
    zoom.set_xticks(
        model_input * (1 + ppm_ticks * 1e-6), [str(value).replace("-", "\N{MINUS SIGN}") for value in ppm_ticks]
    )
    ax.set_ylabel("MS1 intensity /\noverview maximum", fontsize=small)
    zoom.tick_params(axis="y", labelleft=False)
    n_spectra = example["selection"]["n_spectra"]
    species = next(
        row["species"]
        for row in example["selection"]["datasets"]["definitions"]
        if row["dataset"] == selected["dataset"]
    )
    ax.set_title(
        f"{species} (MS1 scan #{raw['ms1_native_scan']}; MS2 scan #{raw['ms2_native_scan']})",
        fontsize=medium,
        loc="left",
        pad=small / 2,
    )
    return {
        "dataset": selected["dataset"],
        "reference_spectrum_index": selected["spec_idx"],
        "ms2_native_scan": raw["ms2_native_scan"],
        "ms1_native_scan": raw["ms1_native_scan"],
        "scan_identifiers": {
            "type": "native Thermo RAW scan number",
            "base": 1,
            "scope": "source RAW MS controller, across MS levels",
        },
        "selection_distance": example["selection"]["distance"],
        "selection_population_spectra": n_spectra,
        "observed_ms1_mz": observed,
        "model_input_mz": model_input,
        "ppm_interval_centre": "historical model input; isolation target in this comparison",
        "ppm_half_width_th": half_ppm,
        "isolation_width_th": width,
        "isolation_to_ppm_width_ratio": width / (2 * half_ppm),
        "display_limits_mz": list(limits),
        "zoom_limits_mz": list(zoom_limits),
        "zoom_half_width_ppm": zoom_ppm,
        "scan_views": 2,
        "outside_isolation_display": "grey background and muted measured signal",
        "intensity_normalization": "one overview maximum and identical y limits for both views",
        "normalization_intensity": scale,
    }
