"""DIA fragment evidence for Figure 6, drawn from the recorded ILWPVEITL extraction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation

from experiments.dark_immunopeptidome import figure6
from experiments.dark_immunopeptidome.figure6 import BLUE, INK, LW, MUTED, SMALL
from experiments.dark_immunopeptidome.shared.panel_style import AXIS_LABEL_SIZE, FRAGMENT_LABEL_SIZE, ORANGE, XIC_COLORS

SERIES_COLORS = {"b": BLUE, "y": ORANGE}


def fragment_ramp(n: int) -> list[str]:
    """Blue-to-orange fragment colours, ordered by m/z."""
    stops = np.array([to_rgb(color) for color in XIC_COLORS])
    positions = np.linspace(0, 1, len(stops))
    channels = [np.interp(np.linspace(0, 1, n), positions, stops[:, channel]) for channel in range(3)]
    return [to_hex(color) for color in np.column_stack(channels)]


def _ion_label(series: str, number: int, charge: int) -> str:
    charge_mark = "²⁺" if charge == 2 else ""
    return f"{series}{number}{charge_mark}"


def _sequence_coverage(ax: plt.Axes, sequence: str, measured: pd.DataFrame) -> None:
    """Mark observed b ions above the sequence and y ions below it."""
    transform = Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(0.5, 0.86, ax.transAxes)
    pitch = FRAGMENT_LABEL_SIZE * 1.4
    xs = (np.arange(len(sequence)) - (len(sequence) - 1) / 2) * pitch
    letters = []
    for x, letter in zip(xs, sequence, strict=True):
        letters.append(
            ax.text(
                x,
                0,
                letter,
                transform=transform,
                fontsize=FRAGMENT_LABEL_SIZE,
                ha="center",
                va="center",
                color=INK,
            )
        )
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    letter_bounds = Bbox.union([letter.get_window_extent(renderer) for letter in letters])
    bottom, top = transform.inverted().transform([[0, letter_bounds.y0], [0, letter_bounds.y1]])[:, 1]
    clearance = FRAGMENT_LABEL_SIZE / 7
    stem = FRAGMENT_LABEL_SIZE / 3
    covered = {(row.series, int(row.number)) for row in measured.itertuples()}
    for series, sign, base in (("b", 1, top + clearance), ("y", -1, bottom - clearance)):
        for gap in range(1, len(sequence)):
            number = gap if series == "b" else len(sequence) - gap
            if (series, number) not in covered:
                continue
            x = (xs[gap - 1] + xs[gap]) / 2
            offset = -sign * pitch * 0.4
            ax.plot(
                [x, x, x + offset],
                [base, base + sign * stem, base + sign * stem],
                transform=transform,
                color=SERIES_COLORS[series],
                linewidth=LW["large"],
                clip_on=False,
            )


def _fragment_labels(ax: plt.Axes, measured: pd.DataFrame) -> None:
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    padding = FRAGMENT_LABEL_SIZE * ax.figure.dpi / 72 / 10
    placed = [text.get_window_extent(renderer).padded(padding) for text in ax.texts]
    for peak in measured.sort_values("mz").itertuples():
        if peak.charge != 1:
            continue
        label = ax.annotate(
            _ion_label(peak.series, int(peak.number), int(peak.charge)),
            (peak.mz, peak.intensity),
            xytext=(0, 1.5),
            textcoords="offset points",
            fontsize=FRAGMENT_LABEL_SIZE,
            color=SERIES_COLORS[peak.series],
            ha="center",
            va="bottom",
            # A broken neutral leader must remain distinct from the measured peak.
            arrowprops={
                "arrowstyle": "-",
                "color": MUTED,
                "linestyle": "--",
                "linewidth": LW["small"],
                "shrinkA": 1,
                "shrinkB": 1,
            },
        )
        candidates = [
            (offset * FRAGMENT_LABEL_SIZE, 1.5 + level * FRAGMENT_LABEL_SIZE * 0.3)
            for level in range(len(measured) * 4 + 1)
            for offset in (0, -0.3, 0.3, -0.6, 0.6, -0.9, 0.9, -1.2, 1.2, -1.5, 1.5)
        ]
        for position in candidates:
            label.set_position(position)
            label.update_positions(renderer)
            bounds = Text.get_window_extent(label, renderer).padded(padding)
            if (
                ax.bbox.contains(bounds.x0, bounds.y0)
                and ax.bbox.contains(bounds.x1, bounds.y1)
                and not any(bounds.overlaps(box) for box in placed)
            ):
                break
        else:
            raise ValueError(f"DIA fragment {peak.series}{peak.number} cannot fit at the shared font size")
        placed.append(bounds)


def mpnst_mirror(ax: plt.Axes, table: pd.DataFrame) -> None:
    """Mirror observed DIA fragment areas against the recorded AlphaPeptDeep prediction."""
    measured = table[table.source == "measured"]
    predicted = table[table.source == "predicted"]
    ax.set_ylim(-1.4, 2.2)
    ax.set_xlim(0, 1.08 * table.mz.max())
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    for frame, sign in ((measured, 1), (predicted, -1)):
        for series, group in frame.groupby("series"):
            ax.vlines(group.mz, 0, sign * group.intensity, colors=SERIES_COLORS[series], linewidth=LW["large"])
    _sequence_coverage(ax, figure6.EXAMPLE_PEPTIDE, measured)
    ax.set_yticks([1.0, 0.5, 0, -0.5, -1.0])
    ax.set_yticklabels(["1.0", "0.5", "0", "\u22120.5", "\u22121.0"], fontsize=SMALL)
    ax.set_ylabel("intensity (a.u.)", fontsize=AXIS_LABEL_SIZE)
    ax.annotate("DIA", (0.02, 0.98), xycoords="axes fraction", fontsize=SMALL, ha="left", va="top", color=INK)
    ax.annotate(
        "AlphaPeptDeep predicted",
        (0.98, 0.03),
        xycoords="axes fraction",
        fontsize=SMALL,
        ha="right",
        va="bottom",
        color=INK,
    )
    _fragment_labels(ax, measured)


def _parse_fragment_label(label: str) -> tuple[str, int, int]:
    """Split the toolkit's ``b2(+1)`` label into series, number and fragment charge."""
    series = label[0]
    number, charge = label[1:-1].split("(+")
    return series, int(number), int(charge)


def evidence_ppm(ax: plt.Axes, fragments: pd.DataFrame, xlim: tuple[float, float]) -> None:
    """Fragment mass errors at the chromatographic apex."""
    for label, mz, ppm in zip(fragments.fragment, fragments.library_mz, fragments.apex_ppm, strict=True):
        series, _, _ = _parse_fragment_label(label)
        ax.plot([mz], [ppm], "o", color=SERIES_COLORS[series], markersize=2.0)
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    ax.set_xlim(*xlim)
    extent = max(5, float(fragments.apex_ppm.abs().max())) * 1.15
    ax.set_ylim(-extent, extent)
    ax.set_yticks([-5, 0, 5])
    ax.set_yticklabels(["\u22125", "0", "5"], fontsize=SMALL)
    ax.set_xlabel("m/z", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("ppm", fontsize=AXIS_LABEL_SIZE)


def fragment_handles(fragments: pd.DataFrame, alpha: float = 1.0) -> list[Line2D]:
    """Return fragment keys in m/z order for both evidence and standalone exports."""
    ordered = fragments.sort_values("library_mz")
    return [
        Line2D([], [], color=color, lw=LW["large"], alpha=alpha, label=_ion_label(*_parse_fragment_label(ion)))
        for ion, color in zip(ordered.fragment, fragment_ramp(len(ordered)), strict=True)
    ]


def evidence_xic(ax: plt.Axes, xic: pd.DataFrame, fragments: pd.DataFrame) -> None:
    """Plot fragment elution profiles in m/z order."""
    mz = dict(zip(fragments.fragment, fragments.library_mz, strict=True))
    ordered = sorted(xic.columns[1:], key=mz.__getitem__)
    for column, color in zip(ordered, fragment_ramp(len(ordered)), strict=True):
        ax.plot(
            xic.rt_min,
            xic[column] / 1e4,
            color=color,
            linewidth=LW["large"],
            alpha=0.9,
            label=_ion_label(*_parse_fragment_label(column)),
        )
    ax.set_xlabel("RT (min)", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("intensity (10⁴)", fontsize=AXIS_LABEL_SIZE)
    ax.legend(
        handles=fragment_handles(fragments, alpha=0.9),
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncols=2,
        frameon=False,
        fontsize=SMALL,
        handlelength=0.7,
        columnspacing=0.5,
        handletextpad=0.3,
        labelspacing=0.3,
        borderpad=0,
        borderaxespad=0,
    )


def prepare_mirror(fragments: pd.DataFrame) -> pd.DataFrame:
    """Normalize measured and predicted fragment intensities separately.

    Returns
    -------
    pandas.DataFrame
        Fragment m/z, ion series, number, charge, source and normalized intensity.
    """
    rows = []
    for peak in fragments.itertuples():
        series, number, charge = _parse_fragment_label(peak.fragment)
        for source, intensity in (("measured", peak.observed_intensity), ("predicted", peak.predicted_intensity)):
            rows.append(
                {
                    "source": source,
                    "series": series,
                    "number": number,
                    "charge": charge,
                    "mz": peak.library_mz,
                    "intensity": intensity,
                }
            )
    table = pd.DataFrame(rows)
    for source in ("measured", "predicted"):
        mask = table.source.eq(source)
        table.loc[mask, "intensity"] /= table.loc[mask, "intensity"].max()
    return table


def load_evidence(evidence_dir: Path) -> dict:
    """Read the recorded DIA extraction once for composite, panel and legend exports."""
    fragments = pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv")
    receipt = json.loads((evidence_dir / "ilwp_dia_receipt.json").read_text())
    selected = pd.read_parquet(evidence_dir / "selected_report.parquet").iloc[0]
    return {
        "fragments": fragments,
        "mirror": prepare_mirror(fragments),
        "xic": pd.read_csv(evidence_dir / "ilwp_dia_xic.csv").loc[:, ["rt_min", *fragments.fragment]],
        "pep": selected.PEP,
        "correlation": receipt["mirror_pearson"],
    }


def draw_evidence(fig: Figure, evidence: dict) -> list[plt.Axes]:
    """Draw mirrored DIA intensities, fragment mass errors and elution profiles."""
    fragments = evidence["fragments"]
    spectrum_width = figure6.plot_settings.preset_sizes["0.33"]
    elution_width = figure6.plot_settings.preset_sizes["0.15"]
    mirror = figure6._axes(fig, (8, 13, spectrum_width, 20), boxed=False)
    mpnst_mirror(mirror, evidence["mirror"])
    figure6._title(mirror, f"ABL1 intORF DIA evidence\nPEP {evidence['pep']:.0e}; r = {evidence['correlation']:.2f}")
    mirror.tick_params(labelbottom=False)
    ppm = figure6._axes(fig, (8, 6, spectrum_width, 6), boxed=False)
    evidence_ppm(ppm, fragments, mirror.get_xlim())
    xic = figure6._axes(fig, (8 + spectrum_width + 14, 6, elution_width, 27), boxed=False)
    evidence_xic(xic, evidence["xic"], fragments)
    figure6._title(xic, "fragment elution")
    xic.tick_params(axis="x", labelrotation=45)
    return [mirror, ppm, xic]


def export_evidence(output_dir: Path, evidence: dict) -> None:
    """Export an unlettered DIA panel at its measured extent without scaling text.

    Parameters
    ----------
    output_dir : pathlib.Path
        Local artifact directory for PDF, editable SVG and PNG output.
    evidence : dict
        Recorded DIA extraction returned by ``load_evidence``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(figure6.SIZE[0] / figure6.MM, figure6.SIZE[1] / figure6.MM), dpi=300)
    draw_evidence(fig, evidence)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = Bbox.union([ax.get_tightbbox(renderer) for ax in fig.axes])
    margin_mm = 0.8
    left_mm, bottom_mm = np.array([bounds.x0, bounds.y0]) / fig.dpi * figure6.MM
    width_mm, height_mm = np.array([bounds.width, bounds.height]) / fig.dpi * figure6.MM + 2 * margin_mm
    positions = [np.array(ax.get_position().bounds) * np.tile(figure6.SIZE, 2) for ax in fig.axes]
    fig.set_size_inches(width_mm / figure6.MM, height_mm / figure6.MM)
    for ax, (x, y, width, height) in zip(fig.axes, positions, strict=True):
        ax.set_position(
            (
                (x - left_mm + margin_mm) / width_mm,
                (y - bottom_mm + margin_mm) / height_mm,
                width / width_mm,
                height / height_mm,
            )
        )
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"panel_l.{extension}", bbox_inches=None)
    plt.close(fig)
