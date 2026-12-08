"""Draw the AIRR alignment and its CDR-overlapping DIA peptide on a shared canvas."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import ConnectionPatch, Rectangle

from alphanovo.utils.figures.colors import BLUE, INK, ION_COLORS, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.spectra import (
    FRAGMENT_LABEL_SIZE,
    draw_fragment_mark,
    fragment_bonds,
    ion_label,
    parse_fragment_label,
)
from alphanovo.utils.figures.units import PT_PER_INCH
from experiments.plasma.figures.plasma_palette import CDR_COLOR, FRAMEWORK_COLOR
from experiments.plasma.figures.select_cdr_example import residue_differences

SMALL = plot_settings.font_sizes["medium"]
LINEWIDTHS = plot_settings.linewidths
# Sequence-zoom rows in data units: residue centers of the donor BCR and DIA rows, the
# region band above the BCR row, the sequence edges the DIA fragment marks rise from, the
# fragment-label centers, the box around the matched span and the zoom's vertical limits;
# the link joins the upper limit.
BCR_ROW = 4.30
DIA_ROW = 2.40
REGION_BAND = (3.90, 0.8)
REGION_LABEL = 4.80
FRAGMENT_BASES = {"b": 2.82, "y": 1.98}
FRAGMENT_STEM = 0.3
FRAGMENT_LABEL_ROWS = {"b": 3.50, "y": 1.30}
MATCHED_SPAN = (0.95, 3.75)
ZOOM_FRAME = (3.85, 1.65)
ZOOM_BOTTOM = 0.85
ZOOM_TOP = 5.50
# Residue slots across the zoom: the matched span plus as many flanking BCR residues as fit,
# so that a two-digit fragment label stays narrower than one residue.
ZOOM_RESIDUES = 14
# Regions with fewer visible residues than this leave too little room for their name.
REGION_LABEL_MIN_RESIDUES = 2
# Gap between the zoom's left edge and its right-aligned row labels, in residues.
ROW_LABEL_GAP = 0.3


def displayed_fragments(fragments: pd.DataFrame, mass_error_ppm_max: float) -> tuple[pd.DataFrame, float]:
    """Keep the fragments within the mass error limit and correlate them with the prediction.

    A fragment whose chromatogram peaks on an interfering signal carries that signal's mass error,
    so the ladder, the mirror, the mass errors and the chromatograms leave it out.

    Parameters
    ----------
    fragments : pandas.DataFrame
        Extracted fragments with ``apex_ppm``, ``observed_intensity`` and ``predicted_intensity``.
    mass_error_ppm_max : float
        Largest absolute mass error at the chromatographic apex of a displayed fragment.

    Returns
    -------
    tuple of (pandas.DataFrame, float)
        The displayed fragments and the Pearson correlation of their observed and predicted
        intensities, over the fragments with a predicted intensity.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.plasma.figures.plot_cdr_evidence import displayed_fragments
    >>> fragments = pd.DataFrame(
    ...     {
    ...         "fragment": ["y3(+1)", "y4(+1)", "b7(+1)", "y5(+1)"],
    ...         "apex_ppm": [-1.2, 0.4, -20.0, 2.5],
    ...         "observed_intensity": [0.2, 1.0, 0.9, 0.5],
    ...         "predicted_intensity": [0.25, 1.0, 0.02, 0.4],
    ...     }
    ... )
    >>> kept, pearson = displayed_fragments(fragments, mass_error_ppm_max=5.0)
    >>> kept.fragment.tolist(), round(pearson, 2)
    (['y3(+1)', 'y4(+1)', 'y5(+1)'], 0.98)
    """
    kept = fragments.loc[fragments.apex_ppm.abs() <= mass_error_ppm_max]
    predicted = kept.loc[kept.predicted_intensity > 0]
    return kept, float(predicted.observed_intensity.corr(predicted.predicted_intensity))


def _zoom_window(example: dict) -> tuple[int, int]:
    """Return the half-open BCR residue window shown in the zoom."""
    flank = max(0, (ZOOM_RESIDUES - (example["peptide_end"] - example["peptide_start"])) // 2)
    return (
        max(0, example["peptide_start"] - flank),
        min(len(example["alignment_sequence"]), example["peptide_end"] + flank),
    )


def draw_region_context(ax: plt.Axes, example: dict) -> None:
    length = len(example["alignment_sequence"])
    start, stop = example["peptide_start"], example["peptide_end"]
    for region in example["regions"]:
        left, right = region["start"], region["end"]
        name = region["name"].upper()
        ax.add_patch(
            Rectangle(
                (left, 0.86),
                right - left,
                0.30,
                facecolor=CDR_COLOR if name.startswith("CDR") else FRAMEWORK_COLOR,
                edgecolor="none",
            )
        )
        if name.startswith("CDR"):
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
    if not 0 < fraction < 1:
        raise ValueError("The BCR sequence label does not fit the panel width")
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
                facecolor=CDR_COLOR if name.startswith("CDR") else FRAMEWORK_COLOR,
                edgecolor="none",
            )
        )
        if hi - lo < REGION_LABEL_MIN_RESIDUES:
            continue
        ax.text(
            (lo + hi) / 2,
            REGION_LABEL,
            name,
            ha="center",
            va="bottom",
            fontsize=SMALL,
        )
    ax.add_patch(
        Rectangle(
            (start, MATCHED_SPAN[0]),
            stop - start,
            MATCHED_SPAN[1],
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
    for series, bond, number in fragment_bonds(len(dia), covered):
        draw_fragment_mark(ax, series, (start + bond, FRAGMENT_BASES[series]), FRAGMENT_STEM, 0.4)
        ax.text(
            start + bond,
            FRAGMENT_LABEL_ROWS[series],
            ion_label(series, number, 1),
            ha="center",
            va="center",
            color=ION_COLORS[series],
            fontsize=FRAGMENT_LABEL_SIZE,
        )
    for series, direction in (("b", "b →"), ("y", "← y")):
        ax.text(
            left - ROW_LABEL_GAP,
            FRAGMENT_LABEL_ROWS[series],
            direction,
            ha="right",
            va="center",
            color=ION_COLORS[series],
            fontsize=SMALL,
        )
    for label, y in (("BCR", BCR_ROW), ("DIA", DIA_ROW)):
        ax.text(left - ROW_LABEL_GAP, y, label, ha="right", va="center", fontsize=SMALL)
    # The row labels extend into the empty margin left of the axes; the pad keeps the frame strokes.
    ax.set(xlim=(left - 0.1, right + 0.1), ylim=(ZOOM_BOTTOM, ZOOM_TOP))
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
