"""Render donor-linked CDR tracks, matched DIA spectra and DIA fragment traces.

Coordinates in ``examples.json`` are zero-based, half-open offsets in the supplied
AIRR alignment sequence.
"""

import json
import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cdr_example.build_cdr_evidence import residue_differences
from loguru import logger
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.colors import BLUE, ION_COLORS, XIC_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.figures.layout import save_artwork
from alphanovo.utils.figures.plasma_palette import CDR_COLORS, FRAMEWORK_COLOR

SMALL = plot_settings.font_sizes["medium"]
LINEWIDTHS = plot_settings.linewidths
EXPANDED_EVIDENCE_WIDTH_MM = plot_settings.preset_sizes["0.75"]
EXPANDED_EVIDENCE_HEIGHT_MM = plot_settings.preset_sizes["0.25"] + 7 * SMALL * 25.4 / 72


@dataclass
class CDREvidence:
    """Selected AIRR example and the measured and predicted DIA evidence used in both layouts."""

    directory: Path
    example: dict
    spectrum: pd.DataFrame
    fragments: pd.DataFrame
    xic: pd.DataFrame


def load_cdr_evidence(directory: Path) -> CDREvidence:
    """Read the selected AIRR example, single-scan spectrum and fragment chromatograms.

    Parameters
    ----------
    directory : Path
        Evidence root containing the selected example and its tables.

    Returns
    -------
    CDREvidence
        The selected record, filtered mirror spectrum and original fragment evidence.
    """
    examples = json.loads((directory / "examples.json").read_text())
    if len(examples) != 1:
        raise ValueError("Figure 4 requires exactly one selected evidence example")
    example = examples[0]
    assert Path(example["id"]).name == example["id"]
    source = directory / example["id"]
    return CDREvidence(
        directory=directory,
        example=example,
        spectrum=_load_dia_spectrum(source, example),
        fragments=pd.read_csv(source / "dia_fragments.csv"),
        xic=pd.read_csv(source / example["xic_file"]),
    )


def _ion_label(series: str, number: int, charge: int, *, explicit_charge: bool = False) -> str:
    assert series in ION_COLORS
    assert number > 0
    assert charge > 0
    suffix = f"^{{{charge}+}}" if charge > 1 or explicit_charge else ""
    return f"${series}_{{{number}}}{suffix}$"


def _parse_fragment(label: str) -> tuple[str, int, int]:
    match = re.fullmatch(r"([by])(\d+)\(\+(\d+)\)", label)
    if match is None:
        raise ValueError(f"Expected fragment label such as b2(+1), received {label!r}")
    series, number, charge = match.groups()
    assert series in ION_COLORS
    assert int(number) > 0
    assert int(charge) > 0
    return series, int(number), int(charge)


def _fragment_colors(count: int) -> list[str]:
    assert count > 0
    assert count <= len(XIC_COLORS)
    return list(XIC_COLORS[:count])


def _label_peaks(ax: plt.Axes, measured: pd.DataFrame, headroom: float) -> float:
    peaks = measured.loc[(measured.charge == 1) & (measured.intensity > 0)].sort_values("observed_mz")
    assert len(peaks) <= 100
    placed = []
    renderer = ax.figure.canvas.get_renderer()
    reserved = [
        text.get_window_extent(renderer)
        for text in ax.texts
        if text.get_visible() and text.get_gid() == "mirror_acquisition"
    ]
    for peak in peaks.itertuples():
        label = ax.annotate(
            _ion_label(peak.series, int(peak.number), int(peak.charge)),
            (peak.observed_mz, peak.intensity),
            xytext=(0, 1),
            textcoords="offset points",
            fontsize=plot_settings.font_sizes["medium"],
            ha="center",
            va="bottom",
            color=ION_COLORS[peak.series],
            gid="fragment_label",
        )
        for level in range(len(peaks) + 1):
            label.set_position((0, 1 + level * plot_settings.font_sizes["medium"]))
            box = label.get_window_extent(renderer).expanded(1.12, 1.03)
            if not any(box.overlaps(previous) for previous in placed + reserved):
                placed.append(box)
                break
        else:
            raise ValueError("Could not place fragment labels without overlap")
    if placed:
        highest = max(box.y1 for box in placed)
        reserved = ax.transAxes.transform((0, headroom))[1]
        return max(0, highest - reserved) / ax.get_window_extent().height
    return 0


def _fit_peak_labels(ax: plt.Axes, measured: pd.DataFrame, *, headroom: float = 0.82) -> None:
    for _ in range(12):
        for label in list(ax.texts):
            if label.get_gid() == "fragment_label":
                label.remove()
        excess = _label_peaks(ax, measured, headroom)
        if excess * ax.get_window_extent().height <= 0.25:
            return
        lower, upper = ax.get_ylim()
        ax.set_ylim(lower, upper + 2 * excess * (upper - lower))
    raise ValueError("Cannot fit fragment labels below the sequence band")


def _validate_spectrum_values(table: pd.DataFrame) -> None:
    values = table[["mz", "intensity"]].to_numpy()
    if not np.isfinite(values).all() or (table.intensity < 0).any() or table.intensity.max() > 1.00001:
        raise ValueError("DIA spectrum requires finite masses and nonnegative normalized intensities")


def _load_dia_spectrum(directory: Path, example: dict) -> pd.DataFrame:
    path = directory / "dia_spectrum.csv"
    table = pd.read_csv(path)
    if set(table.source) != {"measured", "predicted"}:
        raise ValueError("DIA mirror requires both measured and library-predicted fragments")
    _validate_spectrum_values(table)
    measured = table.loc[table.source == "measured"]
    if (
        not measured.scan_num.eq(measured.scan_num.iloc[0]).all()
        or not measured.rt_min.eq(measured.rt_min.iloc[0]).all()
    ):
        raise ValueError("DIA mirror fragments must originate from one scan")
    observed = measured.loc[measured.intensity > 0]
    missing = measured.loc[measured.intensity == 0]
    if not np.isfinite(observed[["observed_mz", "ppm"]].to_numpy()).all():
        raise ValueError("Observed DIA fragments require measured mass and mass error")
    if not missing[["observed_mz", "ppm"]].isna().all().all():
        raise ValueError("Unobserved DIA fragments must not carry a measured mass or mass error")
    expected_ppm = (observed.observed_mz - observed.mz) / observed.mz * 1e6
    if not np.allclose(observed.ppm, expected_ppm, rtol=1e-5, atol=1e-6):
        raise ValueError("DIA fragment mass errors disagree with the selected scan's measured masses")
    return _filter_fragment_errors(table, example["max_fragment_error_ppm"])


def _validate_fragment_error_limit(limit: float) -> None:
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Maximum fragment error must be a finite positive number of ppm")


def _filter_fragment_errors(table: pd.DataFrame, limit: float) -> pd.DataFrame:
    _validate_fragment_error_limit(limit)
    measured = table.source.eq("measured")
    retained = table.loc[~measured | table.intensity.eq(0) | table.ppm.abs().le(limit)].copy()
    retained_measured = retained.source.eq("measured")
    maximum = retained.loc[retained_measured, "intensity"].max()
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("Fragment error filtering must leave a positive observed ion")
    retained.loc[retained_measured, "intensity"] /= maximum
    return retained


def _mirror_statistics(table: pd.DataFrame, dia_pep: float) -> tuple[float, int]:
    if (
        isinstance(dia_pep, bool)
        or not isinstance(dia_pep, (int, float))
        or not np.isfinite(dia_pep)
        or not 0 <= dia_pep <= 1
    ):
        raise ValueError("DIA PEP must be a finite probability between zero and one")
    observed = table.loc[table.source.eq("measured") & table.intensity.gt(0), ["fragment", "intensity"]]
    predicted = table.loc[table.source.eq("predicted"), ["fragment", "intensity"]]
    shared = observed.merge(
        predicted, on="fragment", how="inner", validate="one_to_one", suffixes=("_observed", "_predicted")
    )
    values = shared[["intensity_observed", "intensity_predicted"]]
    if len(shared) < 3 or not np.isfinite(values.to_numpy()).all() or values.nunique().le(1).any():
        raise ValueError("Mirror correlation requires at least three shared ions with nonzero intensity variance")
    return float(np.corrcoef(values.to_numpy().T)[0, 1]), len(shared)


def _draw_mirror(ax: plt.Axes, table: pd.DataFrame) -> None:
    assert set(table.series) <= set(ION_COLORS)
    ax.axhline(0, color="#8A93A1", linewidth=LINEWIDTHS["small"], linestyle="--")
    for source, sign in (("measured", 1), ("predicted", -1)):
        frame = table.loc[table.source == source]
        if source == "measured":
            frame = frame.loc[frame.intensity > 0].assign(mz=lambda rows: rows.observed_mz)
        for series, group in frame.groupby("series", sort=True):
            ax.vlines(group.mz, 0, sign * group.intensity, colors=ION_COLORS[series], linewidth=LINEWIDTHS["large"])
    ax.set(ylim=(-1.4, 2.0), yticks=[-1, -0.5, 0, 0.5, 1])
    ax.set_yticklabels(["\u22121.0", "\u22120.5", "0", "0.5", "1.0"])
    ax.set_ylabel("Normalized\nintensity (a.u.)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.text(
        0.98,
        0.97,
        "DIA observed",
        transform=ax.transAxes,
        fontsize=SMALL,
        va="top",
        ha="right",
        color="#1E2530",
        gid="mirror_acquisition",
    )
    ax.text(
        0.98,
        0.03,
        "AlphaPeptDeep predicted",
        transform=ax.transAxes,
        fontsize=SMALL,
        va="bottom",
        ha="right",
        color="#1E2530",
    )
    stylize(ax)


def _draw_ppm(ax: plt.Axes, fragments: pd.DataFrame, limits: tuple[float, float], max_error_ppm: float) -> None:
    _validate_fragment_error_limit(max_error_ppm)
    finite = fragments.loc[fragments.intensity > 0]
    if not np.isfinite(finite.ppm).all() or finite.ppm.abs().gt(max_error_ppm).any():
        raise ValueError("Observed ppm points violate the configured fragment error limit")
    assert len(finite) <= len(fragments)
    assert limits[0] < limits[1]
    for row in finite.itertuples():
        ax.scatter(
            [row.mz],
            [row.ppm],
            color=ION_COLORS[row.series],
            s=plot_settings.marker_areas["small"],
            linewidths=0,
        )
    ax.axhline(0, color="#8A93A1", linewidth=LINEWIDTHS["small"], linestyle="--")
    ax.set(
        xlim=limits,
        ylim=(-max_error_ppm, max_error_ppm),
        yticks=[-max_error_ppm, 0, max_error_ppm],
        xlabel="$m/z$",
        ylabel="DIA\nppm",
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    stylize(ax)


def _draw_xic(
    ax: plt.Axes, xic: pd.DataFrame, fragments: pd.DataFrame, example: dict, *, legend_spacing: float = 0.05
) -> None:
    if fragments.fragment.duplicated().any():
        raise ValueError("DIA fragment labels must be unique")
    masses = fragments.set_index("fragment").library_mz.to_dict()
    ordered = sorted(xic.columns.drop("rt_min"), key=masses.__getitem__)
    xic = xic.loc[xic.rt_min.between(example["dia_rt_start"], example["dia_rt_stop"])].copy()
    if not np.isfinite(xic.to_numpy()).all() or (xic[ordered] < 0).any().any():
        raise ValueError("DIA chromatograms must contain finite retention times and nonnegative intensities")
    if len(xic) < 2 or not np.all(np.diff(xic.rt_min) > 0):
        raise ValueError("DIA chromatograms require increasing actual scan retention times")
    maximum = float(xic[ordered].to_numpy().max())
    exponent = int(np.floor(np.log10(maximum))) if maximum > 0 else 0
    scale = 10.0**exponent
    for label, color in zip(ordered, _fragment_colors(len(ordered)), strict=True):
        ax.plot(
            xic.rt_min,
            xic[label] / scale,
            color=color,
            linewidth=LINEWIDTHS["large"],
            alpha=1,
            label=_ion_label(*_parse_fragment(label), explicit_charge=True),
        )
    ax.set(
        xlabel="RT (min)",
        ylabel=f"Intensity ($10^{{{exponent}}}$ a.u.)",
        xlim=(example["dia_rt_start"], example["dia_rt_stop"]),
    )
    ax.set_ylim(0, max(maximum / scale, 1) * 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_title("DIA fragments", fontsize=SMALL, pad=1)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.04, 0.5),
        ncols=1,
        frameon=False,
        fontsize=SMALL,
        handlelength=1.4,
        handletextpad=0.3,
        labelspacing=legend_spacing,
        borderpad=0,
        borderaxespad=0,
    )
    stylize(ax)


def _fit_axes(axes: list[plt.Axes], bounds: list[tuple[float, float, float, float]]) -> None:
    assert len(axes) == len(bounds)
    figure = axes[0].figure
    pixels_per_mm = figure.dpi / 25.4
    page_width, page_height = figure.get_size_inches() * 25.4
    for _ in range(4):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        margins = []
        for ax in axes:
            actual, tight = ax.get_window_extent(renderer), ax.get_tightbbox(renderer)
            margins.append(
                np.maximum(
                    0,
                    np.array([actual.x0 - tight.x0, actual.y0 - tight.y0, tight.x1 - actual.x1, tight.y1 - actual.y1]),
                )
                / pixels_per_mm
            )
        shared_left = max(item[0] for item in margins)
        shared_right = max(item[2] for item in margins)
        for ax, (left, bottom, width, height), margin in zip(axes, bounds, margins, strict=True):
            inner = (
                left + shared_left + 0.35,
                bottom + margin[1] + 0.35,
                width - shared_left - shared_right - 0.7,
                height - margin[1] - margin[3] - 0.7,
            )
            if min(inner[2:]) <= 1:
                raise ValueError("Example bounds are too small for manuscript-size axes and labels")
            ax.set_position(
                [inner[0] / page_width, inner[1] / page_height, inner[2] / page_width, inner[3] / page_height]
            )


def _draw_sequence_header(ax: plt.Axes, header: str) -> None:
    ax.set_axis_off()
    ax.text(
        0,
        1,
        header,
        transform=ax.transAxes,
        fontsize=plot_settings.font_sizes["medium"],
        va="top",
    )


def _sequence_header_height_mm(figure: plt.Figure, header: str) -> float:
    text = figure.text(
        0,
        0,
        header,
        fontsize=plot_settings.font_sizes["medium"],
    )
    height_mm = text.get_window_extent(figure.canvas.get_renderer()).height / figure.dpi * 25.4
    text.remove()
    assert height_mm > 0
    return height_mm + 0.7


def _draw_region_context(ax: plt.Axes, example: dict, *, compact: bool = False) -> None:
    length = len(example["alignment_sequence"])
    start, stop = example["peptide_start"], example["peptide_end"]
    assert 0 <= start < stop <= length
    for region in example["regions"]:
        left, right = region["start"], region["end"]
        assert 0 <= left < right <= length
        name = region["name"].upper()
        ax.add_patch(
            Rectangle(
                (left, 0.86),
                right - left,
                0.30,
                facecolor="none" if name == "UNANNOTATED" else CDR_COLORS.get(name, FRAMEWORK_COLOR),
                edgecolor="none",
            )
        )
        if name in CDR_COLORS:
            ax.text((left + right) / 2, 1.27, name.upper(), ha="center", va="bottom", fontsize=SMALL)
    ax.add_patch(
        Rectangle((start, 0.81), stop - start, 0.40, fill=False, edgecolor=BLUE, linewidth=LINEWIDTHS["large"])
    )
    if compact:
        label = ax.text(
            0,
            1.01,
            f"BCR sequence (1-{length} aa)\n{example['donor']} / {example['locus']} / {example['cdr'].replace(' / ', '-')}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=SMALL,
        )
        renderer = ax.figure.canvas.get_renderer()
        label_width = label.get_window_extent(renderer).width
        gap = SMALL * ax.figure.dpi / 72 * 0.5
        fraction = (label_width + gap) / ax.bbox.width
        assert 0 < fraction < 1
        ax.set(xlim=(-length * fraction / (1 - fraction), length), ylim=(0.65, 2.1))
        ax.set_axis_off()
        return
    ax.text(length / 2, 2.0, f"BCR sequence (1-{length} aa)", ha="center", va="top", fontsize=SMALL)
    overlap = "/".join(
        region["name"].upper().replace("FWR", "FR").replace("UNANNOTATED", "Unannotated")
        for region in example["regions"]
        if max(start, region["start"]) < min(stop, region["end"])
    )
    ax.text(
        length / 2,
        0.06,
        f"Peptide {start + 1}-{stop} / {overlap}\nZoom: {max(0, start - 4) + 1}-{min(length, stop + 4)}",
        ha="center",
        va="bottom",
        fontsize=SMALL,
    )
    ax.set(xlim=(0, length), ylim=(0, 2.1))
    ax.set_axis_off()


def _outline_residue_differences(ax: plt.Axes, differences: list[dict]) -> None:
    for difference in differences:
        for baseline in (4.30, 2.25):
            ax.add_patch(
                Rectangle(
                    (difference["airr_position"] + 0.08, baseline - 0.36),
                    0.84,
                    0.72,
                    fill=False,
                    edgecolor=BLUE,
                    linewidth=LINEWIDTHS["small"],
                    gid="residue_difference",
                )
            )


def _draw_sequence_zoom(ax: plt.Axes, example: dict, measured: pd.DataFrame) -> None:
    sequence = example["alignment_sequence"]
    start, stop = example["peptide_start"], example["peptide_end"]
    dia = example["dia_sequence"]
    differences = residue_differences(example)
    left, right = max(0, start - 4), min(len(sequence), stop + 4)
    for region in example["regions"]:
        lo, hi = max(left, region["start"]), min(right, region["end"])
        if lo >= hi:
            continue
        name = region["name"].upper()
        ax.add_patch(
            Rectangle(
                (lo, 3.90),
                hi - lo,
                0.8,
                facecolor="none" if name == "UNANNOTATED" else CDR_COLORS.get(name, FRAMEWORK_COLOR),
                edgecolor="none",
            )
        )
        ax.text(
            (lo + hi) / 2,
            4.80,
            name.replace("FWR", "FR").replace("UNANNOTATED", "Unannotated"),
            ha="center",
            va="bottom",
            fontsize=SMALL,
        )
    ax.add_patch(
        Rectangle(
            (start, 0.55),
            stop - start,
            4.15,
            fill=False,
            edgecolor=BLUE,
            linewidth=LINEWIDTHS["small"],
            gid="matched_span",
        )
    )
    for index in range(left, right):
        ax.text(
            index + 0.5,
            4.30,
            sequence[index].replace("I", "L"),
            ha="center",
            va="center",
            fontsize=SMALL,
            color="#1E2530" if start <= index < stop else "#707780",
            gid="airr_residue",
        )
    for index, letter in enumerate(dia):
        ax.text(
            start + index + 0.5,
            2.25,
            letter.replace("I", "L"),
            ha="center",
            va="center",
            fontsize=SMALL,
            color="#1E2530",
            gid="dia_residue",
        )
    _outline_residue_differences(ax, differences)
    covered = {(row.series, int(row.number)) for row in measured.itertuples() if row.intensity > 0}
    for series, sign, baseline in (("b", 1, 2.65), ("y", -1, 1.85)):
        for gap in range(1, len(dia)):
            number = gap if series == "b" else len(dia) - gap
            if (series, number) in covered:
                x = start + gap
                ax.plot(
                    [x, x, x - sign * 0.4],
                    [baseline, baseline + sign * 0.3, baseline + sign * 0.3],
                    color=ION_COLORS[series],
                    linewidth=LINEWIDTHS["large"],
                    gid="fragment_bracket",
                )
                ax.text(
                    x,
                    baseline + sign * 0.8,
                    _ion_label(series, number, 1),
                    ha="center",
                    va="center",
                    color=ION_COLORS[series],
                    fontsize=SMALL,
                    gid="fragment_number",
                )
        ax.text(
            start - 0.7,
            baseline + sign * 0.8,
            "b →" if series == "b" else "← y",
            ha="right",
            va="center",
            color=ION_COLORS[series],
            fontsize=SMALL,
        )
    for label, y in (("BCR", 4.30), ("DIA", 2.25)):
        ax.text(left - 0.8, y, label, ha="right", va="center", fontsize=SMALL)
    ax.text(
        (left + right) / 2,
        0.25,
        f"BCR {left + 1}-{right}" + ("    D/N outlined" if differences else ""),
        ha="center",
        va="top",
        fontsize=SMALL,
    )
    ax.set(xlim=(left - 4.5, right + 0.5), ylim=(-0.6, 5.50))
    ax.set_axis_off()


def _link_sequence_zoom(axes: dict[str, plt.Axes], example: dict, *, locator_above: bool = False) -> None:
    start = max(0, example["peptide_start"] - 4)
    stop = min(len(example["alignment_sequence"]), example["peptide_end"] + 4)
    overview, zoom = axes["region_track"], axes["sequence_zoom"]
    source_left, source_right, source_bottom = start, stop, 0.76
    for axis, bounds in (
        (overview, (source_left, source_bottom, source_right - source_left, 0.5)),
        (zoom, (start, 3.85, stop - start, 1.65 if locator_above else 0.9)),
    ):
        axis.add_patch(
            Rectangle(
                bounds[:2],
                bounds[2],
                bounds[3],
                fill=False,
                edgecolor="0.55",
                linewidth=LINEWIDTHS["medium"],
                gid="sequence_zoom_box",
            )
        )
    corners = (
        [((source_left, source_bottom), (start, 5.5)), ((source_right, source_bottom), (stop, 5.5))]
        if locator_above
        else [((start, 0.76), (stop, 3.85)), ((start, 1.26), (stop, 4.75))]
    )
    for source, target in corners:
        connector = ConnectionPatch(
            xyA=source,
            xyB=target,
            coordsA=overview.transData,
            coordsB=zoom.transData,
            color="0.55",
            linewidth=LINEWIDTHS["medium"],
            arrowstyle="-",
            clip_on=False,
            zorder=0,
        )
        overview.figure.add_artist(connector)


def _add_sequence_zoom(
    figure: plt.Figure, bounds: tuple, example: dict, measured: pd.DataFrame, padding_mm: float = 0
) -> tuple:
    left, bottom, width, height = bounds
    probe = figure.text(0, 0, "CDR1\nAIRR\nb ions\nDIA\ny ions\nPeptide", fontsize=SMALL, linespacing=1.2)
    zoom_height = probe.get_window_extent(figure.canvas.get_renderer()).height / figure.dpi * 25.4 + 1 + padding_mm
    probe.remove()
    page_width, page_height = figure.get_size_inches() * 25.4
    assert zoom_height < height
    axis = figure.add_axes(
        [
            left / page_width,
            (bottom + height - zoom_height) / page_height,
            width / page_width,
            zoom_height / page_height,
        ]
    )
    _draw_sequence_zoom(axis, example, measured)
    return axis, height - zoom_height


def _add_sequence_context(
    figure: plt.Figure, bounds_mm: tuple[float, float, float, float], header: str
) -> tuple[dict[str, plt.Axes], float]:
    left, bottom, width, height = bounds_mm
    header_height = _sequence_header_height_mm(figure, header)
    body_height = height - header_height
    assert body_height > 0
    page_width, page_height = figure.get_size_inches() * 25.4
    axes = {
        "header": figure.add_axes(
            [
                (left + 0.35) / page_width,
                (bottom + body_height + 0.35) / page_height,
                (width - 0.7) / page_width,
                (header_height - 0.7) / page_height,
            ]
        )
    }
    _draw_sequence_header(axes["header"], header)
    return axes, body_height


def _add_xic_context(
    figure: plt.Figure, bounds_mm: tuple[float, float, float, float], example: dict
) -> tuple[plt.Axes, float]:
    left, bottom, width, height = bounds_mm
    probe = figure.text(
        0, 0, "AIRR variable region\nCDR1\nPeptide position\nSequence zoom", fontsize=SMALL, linespacing=1.5
    )
    track_height = probe.get_window_extent(figure.canvas.get_renderer()).height / figure.dpi * 25.4 + 4.5
    probe.remove()
    page_width, page_height = figure.get_size_inches() * 25.4
    axis = figure.add_axes(
        [
            (left + 0.35) / page_width,
            (bottom + height - track_height + 0.35) / page_height,
            (width - 0.7) / page_width,
            (track_height - 0.7) / page_height,
        ]
    )
    _draw_region_context(axis, example)
    return axis, track_height


def draw_single_example(  # noqa: PLR0915
    figure: plt.Figure,
    bounds_mm: tuple[float, float, float, float],
    evidence: CDREvidence,
    *,
    sequence_padding_mm: float = 0,
    locator_above: bool = False,
) -> dict[str, plt.Axes]:
    """Draw one donor-peptide example with its chromatogram beside its spectrum.

    Parameters
    ----------
    figure
        Styled destination figure.
    bounds_mm
        Left, bottom, width and height in millimetres.
    evidence
        The selected AIRR example, single-scan DIA spectrum and fragment traces.
    sequence_padding_mm
        Additional vertical space for the AIRR and DIA sequence annotations.
    locator_above
        Place the AIRR locator above the enlarged sequence instead of the XIC.

    Returns
    -------
    dict
        Header, region track, mirror, ppm and XIC axes. No panel stamps are added.
    """
    left, bottom, width, height = bounds_mm
    assert width > 0
    assert height > 0
    example, mirror = evidence.example, evidence.spectrum
    left_width = width * 0.65
    header = f"{example['donor']} / {example['locus']} / {example['cdr']} / DIA PEP {example['dia_pep']:.4g}"
    if locator_above:
        axes, body_height = {}, height
    else:
        axes, body_height = _add_sequence_context(figure, (left, bottom, left_width, height), header)
    axes.update({name: figure.add_axes([0.1, 0.1, 0.8, 0.8]) for name in ("mirror", "ppm", "xic")})
    if locator_above:
        track_height = 4 * SMALL * 25.4 / 72
        page_width, page_height = figure.get_size_inches() * 25.4
        axes["region_track"] = figure.add_axes(
            [
                left / page_width,
                (bottom + body_height - track_height + SMALL * 25.4 / 72) / page_height,
                left_width / page_width,
                track_height / page_height,
            ]
        )
        _draw_region_context(axes["region_track"], example, compact=True)
        body_height -= track_height
        xic_height = body_height

    axes["sequence_zoom"], body_height = _add_sequence_zoom(
        figure,
        (left, bottom, left_width, body_height),
        example,
        mirror[mirror.source == "measured"],
        sequence_padding_mm,
    )
    if locator_above:
        body_height -= SMALL * 25.4 / 72
    _draw_mirror(axes["mirror"], mirror)
    if locator_above:
        axes["mirror"].set_ylim(-1.4, 1.4)
        acquisition = next(text for text in axes["mirror"].texts if text.get_gid() == "mirror_acquisition")

    masses = pd.concat(
        [
            mirror.loc[mirror.source == "predicted", "mz"],
            mirror.loc[(mirror.source == "measured") & (mirror.intensity > 0), "observed_mz"],
            evidence.fragments.library_mz,
        ]
    )
    minimum, maximum = float(masses.min()), float(masses.max())
    limits = (minimum - (maximum - minimum) * 0.03, maximum + (maximum - minimum) * 0.03)
    axes["mirror"].set_xlim(*limits)
    axes["mirror"].tick_params(labelbottom=False)
    _draw_ppm(axes["ppm"], mirror.loc[mirror.source == "measured"], limits, example["max_fragment_error_ppm"])
    _draw_xic(axes["xic"], evidence.xic, evidence.fragments, example, legend_spacing=0.4 if locator_above else 0.05)
    ppm_height = max(body_height * 0.25, 5 * SMALL * 25.4 / 72 + 2.0)
    if not locator_above:
        axes["region_track"], track_height = _add_xic_context(
            figure, (left + left_width, bottom, width - left_width, height), example
        )
        xic_height = height - track_height
    cells = [
        (left, bottom + ppm_height, left_width, body_height - ppm_height),
        (left, bottom, left_width, ppm_height),
        (left + left_width, bottom, width - left_width, xic_height),
    ]
    _fit_axes([axes["mirror"], axes["ppm"]], cells[:2])
    _fit_axes([axes["xic"]], cells[2:])
    if locator_above:
        acquisition.set_visible(False)
        _label_peaks(axes["mirror"], mirror[mirror.source == "measured"], headroom=0.95)
        renderer = figure.canvas.get_renderer()
        label_top = max(
            text.get_window_extent(renderer).y1 for text in axes["mirror"].texts if text.get_gid() == "fragment_label"
        )
        heading_y = axes["mirror"].transAxes.inverted().transform((0, label_top + SMALL * figure.dpi / 72 * 0.2))[1]
        acquisition.set_visible(True)
        acquisition.set_position((0.98, heading_y))
        acquisition.set_verticalalignment("bottom")

    else:
        _fit_peak_labels(axes["mirror"], mirror[mirror.source == "measured"], headroom=0.95)
    figure.canvas.draw()
    tick_boxes = [label.get_window_extent(figure.canvas.get_renderer()) for label in axes["mirror"].get_yticklabels()]
    if any(lower.y1 >= upper.y0 for lower, upper in pairwise(tick_boxes)):
        axes["mirror"].set_yticks([-1, 0, 1], labels=["\u22121.0", "0", "1.0"])
    _link_sequence_zoom(axes, example, locator_above=locator_above)
    return axes


def render_cdr_evidence(evidence: CDREvidence, output_dir: Path) -> None:
    """Render the selected peptide, spectrum and chromatogram as an unlettered panel.

    Parameters
    ----------
    evidence : CDREvidence
        Selected example with its observed spectrum and fragment traces.
    output_dir : Path
        Destination for the artwork and mirror statistics.
    """
    width, height = EXPANDED_EVIDENCE_WIDTH_MM, EXPANDED_EVIDENCE_HEIGHT_MM
    figure, _ = create_figure(figsize=(width / 25.4, height / 25.4))
    figure.clear()
    figure.set_layout_engine(None)
    figure.set_dpi(plot_settings.resolution["dpi"])
    draw_single_example(figure, (0, 0, width, height), evidence)
    save_artwork(figure, output_dir / "cdr_evidence.pdf")
    plt.close(figure)
    example = evidence.example
    correlation, count = _mirror_statistics(evidence.spectrum, example["dia_pep"])
    receipt = {
        "input_dir": str(evidence.directory.resolve()),
        "outputs": [f"cdr_evidence.{suffix}" for suffix in ("pdf", "png")],
        "max_fragment_error_ppm": {example["id"]: example["max_fragment_error_ppm"]},
        "mirror_statistics": {
            "method": "Pearson correlation of retained positive same-scan observed intensities and searched-library predictions; inner one-to-one join on fragment identity",
            "examples": {
                example["id"]: {"dia_pep": example["dia_pep"], "pearson_r": correlation, "shared_ion_count": count}
            },
        },
        "width_mm": width,
        "height_mm": height,
        "mirror": (
            "Positive observed b/y 1+/2+ matches from one DIA scan above; searched-library predictions below; "
            "observed ions retained when absolute ppm error is at most the configured limit, then each side normalized separately. "
            "Observed sticks use measured centroid masses; only 1+ ions are labeled"
        ),
        "ppm": "Mass errors for retained positive observed b/y-grid matches; axis and ticks span the inclusive configured error limit",
        "coordinates": "zero-based half-open AIRR alignment offsets",
        "sequence_context": (
            "AIRR flanks and matched span aligned with DIA sequence; displayed residues use L for I/L, "
            "with original sequences retained in inputs. Recorded DIA D/AIRR N differences are outlined "
            "at their literal residue positions without inferring deamidation. "
            "CDR/framework bands on residues; fragment brackets on DIA only"
        ),
        "layout": ("One example: donor and sequence context above DIA mirror and same-scan ppm; DIA XIC right"),
        "xic_display": "Only scans and axis limits inside the original reported RT interval; all fragment traces retained",
        "mass_axes": (
            "Shared DIA spectrum and ppm m/z limits include positive observed and library fragments with 3% padding"
        ),
    }
    (output_dir / "render_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Rendered CDR example {} to {}", example["id"], output_dir)
