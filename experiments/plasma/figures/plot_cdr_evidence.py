"""Draw the AIRR alignment and its CDR-overlapping DIA peptide on a shared canvas."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import ConnectionPatch, Rectangle

from alphanovo.utils.figures.colors import BLUE, INK, ION_COLORS, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.spectra import (
    FRAGMENT_SIDES,
    draw_fragment_mark,
    fragment_bonds,
    ion_label,
    parse_fragment_label,
)
from alphanovo.utils.figures.units import PT_PER_INCH
from experiments.plasma.figures.plasma_palette import CDR_COLORS, FRAMEWORK_COLOR
from experiments.plasma.figures.select_cdr_example import residue_differences

SMALL = plot_settings.font_sizes["medium"]
LINEWIDTHS = plot_settings.linewidths
# Sequence-zoom rows in data units: residue centers of the donor BCR and DIA rows,
# the region band above the BCR row and the zoom's upper edge, which the link joins.
BCR_ROW = 4.30
DIA_ROW = 2.25
REGION_BAND = (3.90, 0.8)
REGION_LABEL = 4.80
ZOOM_FRAME = (3.85, 1.65)
ZOOM_TOP = 5.50
ZOOM_FLANK = 4  # residues shown on each side of the matched span


def _zoom_window(example: dict) -> tuple[int, int]:
    """Return the half-open BCR residue window shown in the zoom."""
    return (
        max(0, example["peptide_start"] - ZOOM_FLANK),
        min(len(example["alignment_sequence"]), example["peptide_end"] + ZOOM_FLANK),
    )


def draw_region_context(ax: plt.Axes, example: dict) -> None:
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
    gap = SMALL * ax.figure.dpi / PT_PER_INCH * 0.5
    fraction = (label_width + gap) / ax.bbox.width
    assert 0 < fraction < 1
    ax.set(xlim=(-length * fraction / (1 - fraction), length), ylim=(0.65, 2.1))
    ax.set_axis_off()


def _outline_residue_differences(ax: plt.Axes, differences: list[dict]) -> None:
    for difference in differences:
        for baseline in (BCR_ROW, DIA_ROW):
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


def draw_sequence_zoom(ax: plt.Axes, example: dict, fragments: pd.DataFrame) -> None:
    sequence = example["alignment_sequence"]
    start, stop = example["peptide_start"], example["peptide_end"]
    dia = example["dia_sequence"]
    differences = residue_differences(example)
    isobaric = [
        {"airr_position": start + offset}
        for offset, (airr, observed) in enumerate(zip(sequence[start:stop], dia, strict=True))
        if {airr, observed} == {"I", "L"}
    ]
    left, right = _zoom_window(example)
    for region in example["regions"]:
        lo, hi = max(left, region["start"]), min(right, region["end"])
        if lo >= hi:
            continue
        name = region["name"].upper()
        ax.add_patch(
            Rectangle(
                (lo, REGION_BAND[0]),
                hi - lo,
                REGION_BAND[1],
                facecolor="none" if name == "UNANNOTATED" else CDR_COLORS.get(name, FRAMEWORK_COLOR),
                edgecolor="none",
            )
        )
        ax.text(
            (lo + hi) / 2,
            REGION_LABEL,
            name.replace("UNANNOTATED", "Unannotated"),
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
            BCR_ROW,
            sequence[index],
            ha="center",
            va="center",
            fontsize=SMALL,
            color=INK if start <= index < stop else MUTED,
            gid="airr_residue",
        )
    for index, letter in enumerate(dia):
        ax.text(
            start + index + 0.5,
            DIA_ROW,
            letter,
            ha="center",
            va="center",
            fontsize=SMALL,
            color=INK,
            gid="dia_residue",
        )
    _outline_residue_differences(ax, [*differences, *isobaric])
    covered = {parse_fragment_label(label)[:2] for label in fragments.fragment}
    bases = {"b": 2.65, "y": 1.85}
    for series, bond, number in fragment_bonds(len(dia), covered):
        draw_fragment_mark(ax, series, (start + bond, bases[series]), 0.3, 0.4)
        ax.text(
            start + bond,
            bases[series] + FRAGMENT_SIDES[series] * 0.8,
            ion_label(series, number, 1),
            ha="center",
            va="center",
            color=ION_COLORS[series],
            fontsize=SMALL,
        )
    for series, direction in (("b", "b →"), ("y", "← y")):
        ax.text(
            start - 0.7,
            bases[series] + FRAGMENT_SIDES[series] * 0.8,
            direction,
            ha="right",
            va="center",
            color=ION_COLORS[series],
            fontsize=SMALL,
        )
    for label, y in (("BCR", BCR_ROW), ("DIA", DIA_ROW)):
        ax.text(left - 0.8, y, label, ha="right", va="center", fontsize=SMALL)
    outlined = " and ".join(relation for relation, rows in (("D/N", differences), ("I/L", isobaric)) if rows)
    ax.text(
        (left + right) / 2,
        0.25,
        f"BCR {left + 1}-{right}" + (f"    {outlined} outlined" if outlined else ""),
        ha="center",
        va="top",
        fontsize=SMALL,
    )
    ax.set(xlim=(left - 4.5, right + 0.5), ylim=(-0.6, ZOOM_TOP))
    ax.set_axis_off()


def link_sequence_zoom(track: plt.Axes, zoom: plt.Axes, example: dict) -> None:
    """Connect the enlarged AIRR region to its location on the donor BCR sequence."""
    left, right = _zoom_window(example)
    for axis, bottom, height in ((track, 0.76, 0.5), (zoom, *ZOOM_FRAME)):
        axis.add_patch(
            Rectangle((left, bottom), right - left, height, fill=False, edgecolor=MUTED, linewidth=LINEWIDTHS["small"])
        )
    for x in (left, right):
        track.figure.add_artist(
            ConnectionPatch(
                (x, 0.76),
                (x, ZOOM_TOP),
                track.transData,
                zoom.transData,
                color=MUTED,
                linewidth=LINEWIDTHS["small"],
                zorder=0,
            )
        )
