"""DIA fragment evidence for Figure 6, drawn from the recorded ILWPVEITL extraction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_hex, to_rgb
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import data, figure6
from experiments.dark_immunopeptidome.figure6 import BLUE, INK, LW, MUTED, SMALL

ORANGE = "#EE6445"
RED = "#9E0142"
SERIES_COLORS = {"b": BLUE, "y": ORANGE}


def _letter(ax: plt.Axes, letter: str) -> None:
    ax.annotate(
        letter,
        (-0.08, 1.12),
        xycoords="axes fraction",
        fontsize=plot_settings.panel_label["size"],
        fontweight=plot_settings.panel_label["weight"],
        ha="left",
    )


def _style(ax: plt.Axes, title: str, *, dummy: bool = False) -> None:
    ax.set_title(title + (" — DUMMY" if dummy else ""), fontsize=SMALL, color=RED if dummy else INK)
    ax.tick_params(labelsize=SMALL)


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fragment_ramp(n: int) -> list[str]:
    """One colour per fragment in m/z order, blue through green and yellow to orange.

    The hue runs the same way as the fragment legend of alphaDIA figure 3f, anchored on this
    figure's blue and orange instead of that paper's endpoints.
    """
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
    charge_mark = "^{2{+}}" if charge == 2 else ""
    return f"${series}_{{{number}}}{charge_mark}$"


def _sequence_coverage(ax: plt.Axes, sequence: str, measured: pd.DataFrame) -> None:
    """The peptide sequence with fragment-coverage brackets, alphaDIA figure 1f style.

    A b_i bracket opens above the backbone gap after residue i, a y_j bracket below the gap
    before the last j residues, each in its series colour.
    """
    # A long sequence shifts left so its coverage brackets clear the top-right corner label.
    step = min(0.036, 0.58 / max(len(sequence), 1))
    center = 0.5 if len(sequence) <= 14 else 0.40
    xs = [center + (i - (len(sequence) - 1) / 2) * step for i in range(len(sequence))]
    for x, letter in zip(xs, sequence, strict=True):
        ax.text(x, 0.87, letter, transform=ax.transAxes, fontsize=SMALL, ha="center", va="center", color=INK)
    covered = {(row.series, int(row.number)) for row in measured.itertuples()}
    for series, sign, base in (("b", 1, 0.915), ("y", -1, 0.825)):
        for gap in range(1, len(sequence)):
            number = gap if series == "b" else len(sequence) - gap
            if (series, number) not in covered:
                continue
            x = (xs[gap - 1] + xs[gap]) / 2
            arm = -0.012 if series == "b" else 0.012
            ax.plot(
                [x, x],
                [base, base + sign * 0.028],
                transform=ax.transAxes,
                color=SERIES_COLORS[series],
                linewidth=LW["small"],
                clip_on=False,
            )
            ax.plot(
                [x, x + arm],
                [base + sign * 0.028] * 2,
                transform=ax.transAxes,
                color=SERIES_COLORS[series],
                linewidth=LW["small"],
                clip_on=False,
            )


def mpnst_mirror(ax: plt.Axes, table: pd.DataFrame, receipt: dict) -> None:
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
    _sequence_coverage(ax, receipt["sequence"], measured)
    ax.set_ylim(-1.4, 2.0)
    ax.set_xlim(0, 1.08 * table.mz.max())
    ax.set_yticks([1.0, 0.5, 0, -0.5, -1.0])
    ax.set_yticklabels(["1.0", "0.5", "0", "\u22120.5", "\u22121.0"], fontsize=SMALL)
    ax.set_xlabel("$m/z$", fontsize=SMALL)
    ax.set_ylabel("Intensity (a.u.)", fontsize=SMALL)
    ax.annotate("Observed", (0.98, 0.97), xycoords="axes fraction", fontsize=SMALL, ha="right", va="top", color=INK)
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
        f"{receipt['gene']} ncORF\nPEP {receipt['pep']:.0e}\nr = {receipt['intensity_pearson']:.2f}",
        (0.02, 0.03),
        xycoords="axes fraction",
        fontsize=SMALL,
        va="bottom",
        color=MUTED,
    )
    _despine(ax)
    _style(ax, "")
    _letter(ax, "")


def _parse_fragment_label(label: str) -> tuple[str, int, int]:
    """Split the toolkit's ``b2(+1)`` label into series, number and fragment charge."""
    series = label[0]
    number, charge = label[1:-1].split("(+")
    return series, int(number), int(charge)


def evidence_ppm(ax: plt.Axes, fragments: pd.DataFrame, xlim: tuple[float, float]) -> None:
    """Per-fragment mass error at the XIC apex, alphaDIA figure 3g bottom strip."""
    for label, mz, ppm in zip(fragments.fragment, fragments.library_mz, fragments.apex_ppm, strict=True):
        series, _, _ = _parse_fragment_label(label)
        ax.plot([mz], [ppm], "o", color=SERIES_COLORS[series], markersize=2.0)
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    ax.set_xlim(*xlim)
    ax.set_ylim(-10, 10)
    ax.set_yticks([-5, 0, 5])
    ax.set_yticklabels(["\u22125", "0", "5"], fontsize=SMALL)
    ax.set_xlabel("$m/z$", fontsize=SMALL)
    ax.set_ylabel("ppm", fontsize=SMALL)
    ax.tick_params(labelsize=SMALL)
    _despine(ax)


def evidence_xic(ax: plt.Axes, xic: pd.DataFrame, fragments: pd.DataFrame) -> None:
    """Fragment elution profiles from the DIA raw, alphaDIA figure 3f: one colour per fragment, ramped in m/z order.

    The legend hangs off the right edge of the axes and lists the fragments in the same m/z
    order as the ramp, one entry per trace.
    """
    mz = dict(zip(fragments.fragment, fragments.library_mz, strict=True))
    ordered = sorted(xic.columns[1:], key=mz.__getitem__)
    handles = []
    for column, color in zip(ordered, fragment_ramp(len(ordered)), strict=True):
        (line,) = ax.plot(
            xic.rt_min,
            xic[column] / 1e4,
            color=color,
            linewidth=LW["small"],
            alpha=0.9,
            label=_ion_label(*_parse_fragment_label(column)),
        )
        handles.append(line)
    ax.set_xlabel("RT (min)", fontsize=SMALL)
    ax.set_ylabel("intensity ($10^4$)", fontsize=SMALL)
    ax.tick_params(labelsize=SMALL)
    _despine(ax)


def prepare_mirror(evidence_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Build the mirror spectrum and metadata from the frozen DIA extraction."""
    fragments = pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv")
    dia_receipt = json.loads((evidence_dir / "ilwp_dia_receipt.json").read_text())
    selected = pd.read_parquet(evidence_dir / "selected_report.parquet").iloc[0]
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
                    "sequence": figure6.EXAMPLE_PEPTIDE,
                }
            )
    table = pd.DataFrame(rows)
    for source in ("measured", "predicted"):
        mask = table.source.eq(source)
        table.loc[mask, "intensity"] /= table.loc[mask, "intensity"].max()
    receipt = {
        "sequence": figure6.EXAMPLE_PEPTIDE,
        "charge": int(selected["Precursor.Charge"]),
        "gene": "ABL1",
        "orf_type": "intORF",
        "pep": float(selected.PEP),
        "intensity_pearson": dia_receipt["mirror_pearson"],
        "observed_side": "DIA XIC-integrated fragment intensity; no DDA spectrum is used",
        "predicted_side": dia_receipt["predicted_side"],
        "dia_raw": dia_receipt["raw"],
    }
    return table, receipt


def draw_evidence(fig: Figure) -> None:
    """Panel k: mirrored DIA fragment intensities, fragment mass errors and fragment elution profiles."""
    evidence_dir = data.INPUTS_DIR / "evidence"
    table, receipt = prepare_mirror(evidence_dir)
    fragments = pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv")
    xic_table = pd.read_csv(evidence_dir / "ilwp_dia_xic.csv").loc[:, ["rt_min", *fragments.fragment]]
    mirror = figure6._axes(fig, (8, 13, 39, 19), boxed=False)
    mpnst_mirror(mirror, table, receipt)
    for text in mirror.texts:
        if text.get_text() == "Observed":
            text.set_text("DIA observed")
        elif text.get_text().startswith("ABL1 ncORF"):
            text.set_text(text.get_text().split("\n", 1)[1].replace("PEP ", "DIA PEP "))
            text.set_position((0.98, 0.85))
            text.set_ha("right")
            text.set_va("top")
    figure6._title(mirror, f"{figure6.EXAMPLE_PEPTIDE} (ABL1 intORF)")
    mirror.set_xlabel("")
    mirror.tick_params(labelbottom=False)
    ppm = figure6._axes(fig, (8, 6, 39, 6), boxed=False)
    evidence_ppm(ppm, fragments, mirror.get_xlim())
    mass_errors = fragments.apex_ppm
    extent = max(10, float(mass_errors.abs().max()) * 1.15)
    ppm.set_ylim(-extent, extent)
    xic = figure6._axes(fig, (58, 6, 19, 26), boxed=False)
    evidence_xic(xic, xic_table, fragments)
    handles, labels = xic.get_legend_handles_labels()
    xic.legend(
        handles,
        labels,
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
