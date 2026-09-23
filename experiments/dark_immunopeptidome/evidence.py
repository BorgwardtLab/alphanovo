"""DIA fragment evidence for Figure 6, drawn from the recorded ILWPVEITL extraction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_hex, to_rgb
from matplotlib.figure import Figure

from experiments.dark_immunopeptidome import figure6
from experiments.dark_immunopeptidome.figure6 import BLUE, INK, LW, MUTED, SMALL

ORANGE = "#EE6445"
SERIES_COLORS = {"b": BLUE, "y": ORANGE}


def fragment_ramp(n: int) -> list[str]:
    """Blue-to-orange fragment colours, ordered by m/z."""
    h0, s0, v0 = rgb_to_hsv(to_rgb(BLUE))
    h1, s1, v1 = rgb_to_hsv(to_rgb(ORANGE))
    colors = []
    for t in np.linspace(0, 1, n):
        hue = h0 + t * (h1 - h0)
        dip = np.sin(np.pi * t)
        colors.append(
            to_hex(hsv_to_rgb((hue, (s0 + t * (s1 - s0)) * (1 - 0.1 * dip), (v0 + t * (v1 - v0)) * (1 - 0.18 * dip))))
        )
    return colors


def _ion_label(series: str, number: int, charge: int) -> str:
    charge_mark = "²⁺" if charge == 2 else ""
    subscript = str(number).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    return f"{series}{subscript}{charge_mark}"


def _sequence_coverage(ax: plt.Axes, sequence: str, measured: pd.DataFrame) -> None:
    """Mark observed b ions above the sequence and y ions below it."""
    xs = [0.5 + (i - (len(sequence) - 1) / 2) * 0.036 for i in range(len(sequence))]
    for x, letter in zip(xs, sequence, strict=True):
        ax.text(x, 0.87, letter, transform=ax.transAxes, fontsize=SMALL, ha="center", va="center", color=INK)
    covered = {(row.series, int(row.number)) for row in measured.itertuples()}
    for series, sign, base in (("b", 1, 0.915), ("y", -1, 0.825)):
        for gap in range(1, len(sequence)):
            number = gap if series == "b" else len(sequence) - gap
            if (series, number) not in covered:
                continue
            x = (xs[gap - 1] + xs[gap]) / 2
            offset = -0.012 if series == "b" else 0.012
            ax.plot(
                [x, x],
                [base, base + sign * 0.028],
                transform=ax.transAxes,
                color=SERIES_COLORS[series],
                linewidth=LW["small"],
                clip_on=False,
            )
            ax.plot(
                [x, x + offset],
                [base + sign * 0.028] * 2,
                transform=ax.transAxes,
                color=SERIES_COLORS[series],
                linewidth=LW["small"],
                clip_on=False,
            )


def mpnst_mirror(ax: plt.Axes, table: pd.DataFrame, pep: float, intensity_pearson: float) -> None:
    """Mirror observed DIA fragment areas against the recorded AlphaPeptDeep prediction."""
    measured = table[table.source == "measured"]
    predicted = table[table.source == "predicted"]

    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    for frame, sign in ((measured, 1), (predicted, -1)):
        for series, group in frame.groupby("series"):
            ax.vlines(group.mz, 0, sign * group.intensity, colors=SERIES_COLORS[series], linewidth=LW["medium"])
    placed: list[tuple[float, float]] = []
    label_width, label_height = 46.0, 0.15
    for peak in measured.sort_values("mz").itertuples():
        if peak.charge != 1:
            continue
        y = peak.intensity + 0.03
        while any(abs(x0 - peak.mz) < label_width and abs(y0 - y) < label_height for x0, y0 in placed):
            y += label_height
        placed.append((peak.mz, y))
        ax.annotate(
            _ion_label(peak.series, int(peak.number), int(peak.charge)),
            (peak.mz, y),
            fontsize=SMALL,
            color=INK,
            ha="center",
            va="bottom",
        )
    _sequence_coverage(ax, figure6.EXAMPLE_PEPTIDE, measured)
    ax.set_ylim(-1.4, 2.0)
    ax.set_xlim(0, 1.08 * table.mz.max())
    ax.set_yticks([1.0, 0.5, 0, -0.5, -1.0])
    ax.set_yticklabels(["1.0", "0.5", "0", "\u22120.5", "\u22121.0"], fontsize=SMALL)
    ax.set_ylabel("Intensity (a.u.)", fontsize=SMALL)
    ax.annotate("DIA observed", (0.98, 0.97), xycoords="axes fraction", fontsize=SMALL, ha="right", va="top", color=INK)
    ax.annotate(
        "AlphaPeptDeep predicted",
        (0.98, 0.03),
        xycoords="axes fraction",
        fontsize=SMALL,
        ha="right",
        va="bottom",
        color=INK,
    )
    ax.annotate(
        f"DIA PEP {pep:.0e}\nr = {intensity_pearson:.2f}",
        (0.98, 0.85),
        xycoords="axes fraction",
        fontsize=SMALL,
        ha="right",
        va="top",
        color=MUTED,
    )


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
    extent = max(10, float(fragments.apex_ppm.abs().max()) * 1.15)
    ax.set_ylim(-extent, extent)
    ax.set_yticks([-5, 0, 5])
    ax.set_yticklabels(["\u22125", "0", "5"], fontsize=SMALL)
    ax.set_xlabel("$m/z$", fontsize=SMALL)
    ax.set_ylabel("ppm", fontsize=SMALL)


def evidence_xic(ax: plt.Axes, xic: pd.DataFrame, fragments: pd.DataFrame) -> None:
    """Plot fragment elution profiles in m/z order."""
    mz = dict(zip(fragments.fragment, fragments.library_mz, strict=True))
    ordered = sorted(xic.columns[1:], key=mz.__getitem__)
    for column, color in zip(ordered, fragment_ramp(len(ordered)), strict=True):
        ax.plot(
            xic.rt_min,
            xic[column] / 1e4,
            color=color,
            linewidth=LW["small"],
            alpha=0.9,
            label=_ion_label(*_parse_fragment_label(column)),
        )
    ax.set_xlabel("RT (min)", fontsize=SMALL)
    ax.set_ylabel("intensity (10⁴)", fontsize=SMALL)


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


def draw_evidence(fig: Figure, evidence_dir: Path) -> None:
    """Panel k: mirrored DIA fragment intensities, fragment mass errors and fragment elution profiles."""
    fragments = pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv")
    receipt = json.loads((evidence_dir / "ilwp_dia_receipt.json").read_text())
    selected = pd.read_parquet(evidence_dir / "selected_report.parquet").iloc[0]
    xic_table = pd.read_csv(evidence_dir / "ilwp_dia_xic.csv").loc[:, ["rt_min", *fragments.fragment]]
    mirror = figure6._axes(fig, (8, 13, 39, 19), boxed=False)
    mpnst_mirror(mirror, prepare_mirror(fragments), float(selected.PEP), receipt["mirror_pearson"])
    figure6._title(mirror, f"{figure6.EXAMPLE_PEPTIDE} (ABL1 intORF)")
    mirror.tick_params(labelbottom=False)
    ppm = figure6._axes(fig, (8, 6, 39, 6), boxed=False)
    evidence_ppm(ppm, fragments, mirror.get_xlim())
    xic = figure6._axes(fig, (58, 6, 19, 26), boxed=False)
    evidence_xic(xic, xic_table, fragments)
    xic.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncols=2,
        frameon=False,
        fontsize=figure6.SMALL,
        handlelength=0.7,
        columnspacing=0.5,
        handletextpad=0.3,
        labelspacing=0.3,
        borderpad=0,
        borderaxespad=0,
    )
    figure6._title(xic, "DIA fragments")
    xic.tick_params(axis="x", labelrotation=45)
