"""DIA fragment evidence for Figure 6, drawn from the recorded ILWPVEITL extraction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation

from alphanovo.utils.figures.colors import BLUE, MUTED, ORANGE, xic_colors
from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome.data import EXAMPLE_PEPTIDE

LW = plot_settings.linewidths
SMALL = plot_settings.font_sizes["medium"]
FRAGMENT_LABEL_SIZE = plot_settings.font_sizes["large"]

SERIES_COLORS = {"b": BLUE, "y": ORANGE}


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
                clip_on=False,
            )


def _fragment_labels(ax: plt.Axes, measured: pd.DataFrame) -> None:
    offsets = {"y7": 1.2 * FRAGMENT_LABEL_SIZE, "b8": 0.3 * FRAGMENT_LABEL_SIZE}
    for peak in measured.sort_values("mz").itertuples():
        if peak.charge != 1:
            continue
        name = _ion_label(peak.series, int(peak.number), int(peak.charge))
        ax.annotate(
            name,
            (peak.mz, peak.intensity),
            xytext=(offsets.get(name, 0), 1.5),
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


def mpnst_mirror(ax: plt.Axes, table: pd.DataFrame) -> None:
    """Mirror observed DIA fragment areas against the recorded AlphaPeptDeep prediction."""
    ax.set_ylim(-1.4, 2.2)
    ax.set_xlim(0, 1.08 * table.mz.max())
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    for column, sign in (("intensity", 1), ("predicted_intensity", -1)):
        for series, group in table.groupby("series"):
            ax.vlines(group.mz, 0, sign * group[column], colors=SERIES_COLORS[series], linewidth=LW["large"])
    _sequence_coverage(ax, EXAMPLE_PEPTIDE, table)
    ax.set_yticks([1.0, 0.5, 0, -0.5, -1.0])
    ax.set_yticklabels(["1.0", "0.5", "0", "\u22120.5", "\u22121.0"])
    ax.set_ylabel("intensity (a.u.)")
    ax.annotate("DIA", (0.02, 0.98), xycoords="axes fraction", ha="left", va="top")
    ax.annotate(
        "AlphaPeptDeep predicted",
        (0.98, 0.03),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
    )
    _fragment_labels(ax, table)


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
    ax.set_yticklabels(["\u22125", "0", "5"])
    ax.set_xlabel("m/z")
    ax.set_ylabel("ppm")


def evidence_xic(ax: plt.Axes, xic: pd.DataFrame, fragments: pd.DataFrame) -> None:
    """Plot fragment elution profiles in m/z order."""
    mz = dict(zip(fragments.fragment, fragments.library_mz, strict=True))
    ordered = sorted(xic.columns[1:], key=mz.__getitem__)
    for column, color in zip(ordered, xic_colors(len(ordered)), strict=True):
        ax.plot(
            xic.rt_min,
            xic[column] / 1e4,
            color=color,
            alpha=0.9,
            label=_ion_label(*_parse_fragment_label(column)),
        )
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("intensity (10⁴)")
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncols=2,
        handlelength=0.7,
        columnspacing=0.5,
        handletextpad=0.3,
        labelspacing=0.3,
    )


def prepare_mirror(fragments: pd.DataFrame) -> pd.DataFrame:
    """Normalize measured and predicted fragment intensities separately."""
    table = fragments.rename(columns={"library_mz": "mz", "observed_intensity": "intensity"}).copy()
    table[["series", "number", "charge"]] = [_parse_fragment_label(label) for label in table.fragment]
    for column in ("intensity", "predicted_intensity"):
        table[column] /= table[column].max()
    return table


def load_evidence(evidence_dir: Path) -> dict:
    """Read the recorded DIA extraction once for the assembled figure."""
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


def draw_evidence(axes: dict[str, plt.Axes], evidence: dict) -> None:
    """Draw mirrored DIA intensities, fragment mass errors and elution profiles."""
    mirror, ppm, xic = (axes[name] for name in ("mirror", "ppm", "xic"))
    mpnst_mirror(mirror, evidence["mirror"])
    mirror.set_title(f"ABL1 intORF DIA evidence\nPEP {evidence['pep']:.0e}; r = {evidence['correlation']:.2f}")
    mirror.tick_params(labelbottom=False)
    evidence_ppm(ppm, evidence["fragments"], mirror.get_xlim())
    evidence_xic(xic, evidence["xic"], evidence["fragments"])
    xic.set_title("fragment elution")
    xic.tick_params(axis="x", labelrotation=45)
