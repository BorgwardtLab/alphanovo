"""Draw measured spectrum annotations, mirrors, mass errors and fragment chromatograms."""

import math
from collections.abc import Collection, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation

from alphanovo.utils.figures.colors import ION_COLORS, MUTED, xic_colors
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.units import PT_PER_INCH

LW = plot_settings.linewidths
FRAGMENT_LABEL_SIZE = plot_settings.annotation["font_size"]
# Fragments are marked above the sequence for b ions and below it for y ions.
FRAGMENT_SIDES = {"b": 1, "y": -1}


def ion_label(series: str, number: int, charge: int) -> str:
    """Format a fragment label.

    Parameters
    ----------
    series : str
        Ion series, b or y.
    number : int
        Fragment position.
    charge : int
        Fragment charge, one or two for these extraction tables.

    Returns
    -------
    str
        Label with a charge mark for doubly charged fragments.
    """
    charge_mark = "²⁺" if charge == 2 else ""
    return f"{series}{number}{charge_mark}"


def fragment_bonds(length: int, fragments: Collection[tuple[str, int]]) -> list[tuple[str, int, int]]:
    """List the observed b and y fragments of a peptide with the bond each one cleaves.

    Parameters
    ----------
    length : int
        Peptide length in residues.
    fragments : collection of tuple of (str, int)
        Observed fragment series and numbers.

    Returns
    -------
    list of tuple of (str, int, int)
        Series, bond and fragment number, b ions first. Bond ``k`` follows the ``k``-th residue,
        so b ion ``k`` and y ion ``length - k`` cleave it.

    Example
    -------
    >>> from alphanovo.utils.figures.spectra import fragment_bonds
    >>> fragment_bonds(4, {("b", 1), ("y", 1), ("y", 3)})
    [('b', 1, 1), ('y', 1, 3), ('y', 3, 1)]
    """
    bonds = []
    for series in FRAGMENT_SIDES:
        for bond in range(1, length):
            number = bond if series == "b" else length - bond
            if (series, number) in fragments:
                bonds.append((series, bond, number))
    return bonds


def draw_fragment_mark(
    ax: plt.Axes, series: str, start: tuple[float, float], stem: float, hook: float, **line
) -> Line2D:
    """Mark an observed fragment at the bond it cleaves.

    The mark rises from the sequence, above it for b ions and below it for y ions, then turns
    toward the terminus the fragment contains.

    Parameters
    ----------
    ax : plt.Axes
        Axes to draw on.
    series : str
        Ion series, b or y.
    start : tuple of float
        Bond position and the sequence edge the mark rises from.
    stem, hook : float
        Rise away from the sequence and turn toward the terminus, in the units of ``start``.
    **line
        Further line properties, such as ``transform``.

    Returns
    -------
    Line2D
        The mark in the series colour.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.spectra import draw_fragment_mark
    >>> fig, ax = plt.subplots()
    >>> mark = draw_fragment_mark(ax, "y", (2.0, 0.0), 0.5, 0.4)
    >>> mark.get_xdata().tolist(), mark.get_ydata().tolist()
    ([2.0, 2.0, 2.4], [0.0, -0.5, -0.5])
    >>> plt.close(fig)
    """
    x, base = start
    sign = FRAGMENT_SIDES[series]
    (mark,) = ax.plot(
        [x, x, x - sign * hook], [base, base + sign * stem, base + sign * stem], color=ION_COLORS[series], **line
    )
    return mark


def draw_sequence_coverage(ax: plt.Axes, sequence: str, measured: pd.DataFrame) -> list[Artist]:
    """Mark observed b ions above the sequence and y ions below it.

    Parameters
    ----------
    ax : plt.Axes
        Spectrum axes.
    sequence : str
        Displayed peptide spelling.
    measured : pd.DataFrame
        Observed fragment series and numbers.

    Returns
    -------
    list of Artist
        The letters and their fragment marks.
    """
    transform = (
        Affine2D().scale(1 / PT_PER_INCH) + ax.figure.dpi_scale_trans + ScaledTranslation(0.5, 0.86, ax.transAxes)
    )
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
    bases = {"b": top + clearance, "y": bottom - clearance}
    marks = [
        draw_fragment_mark(
            ax,
            series,
            ((xs[bond - 1] + xs[bond]) / 2, bases[series]),
            stem,
            pitch * 0.4,
            transform=transform,
            clip_on=False,
        )
        for series, bond, _ in fragment_bonds(len(sequence), covered)
    ]
    return [*letters, *marks]


def draw_fragment_labels(ax: plt.Axes, measured: pd.DataFrame, offsets: dict[str, float]) -> None:
    """Annotate singly charged fragments using measured label offsets.

    Parameters
    ----------
    ax : plt.Axes
        Spectrum axes.
    measured : pd.DataFrame
        Fragment series, number, charge, m/z and normalized intensity.
    offsets : dict of str to float
        Horizontal label offsets in points, keyed by formatted ion label.
    """
    for peak in measured.sort_values("mz").itertuples():
        if peak.charge != 1:
            continue
        name = ion_label(peak.series, int(peak.number), int(peak.charge))
        ax.annotate(
            name,
            (peak.mz, peak.intensity),
            xytext=(offsets.get(name, 0), 1.5),
            textcoords="offset points",
            fontsize=FRAGMENT_LABEL_SIZE,
            color=ION_COLORS[peak.series],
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


def drop_overlapping_labels(ax: plt.Axes) -> None:
    """Remove peak labels that overlap the label of a taller peak.

    Figures without hand-set label offsets use this once the axes have their final size.

    Parameters
    ----------
    ax : plt.Axes
        Spectrum axes with peak labels drawn by :func:`draw_fragment_labels`.
    """
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    labels = [text for text in ax.texts if isinstance(text, Annotation) and text.arrow_patch is not None]
    kept = []
    for label in sorted(labels, key=lambda label: -label.xy[1]):
        # The text box alone, since the full extent of an annotation includes its leader line.
        box = Text.get_window_extent(label, renderer)
        if any(box.overlaps(other) for other in kept):
            label.remove()
        else:
            kept.append(box)


def draw_mirror(  # noqa: PLR0913
    ax: plt.Axes,
    table: pd.DataFrame,
    sequence: str | None,
    label_offsets: dict[str, float],
    *,
    observed_label: str = "DIA",
    predicted_label: str = "AlphaPeptDeep predicted",
) -> None:
    """Mirror observed fragment areas against their recorded prediction.

    Predicted fragments without observed signal appear in the predicted half only.

    Parameters
    ----------
    ax : plt.Axes
        Spectrum axes.
    table : pd.DataFrame
        Normalized intensities and annotations from ``prepare_mirror``.
    sequence : str or None
        Displayed peptide spelling, marked with its fragment coverage above the peaks; ``None``
        when the figure shows the coverage elsewhere.
    label_offsets : dict of str to float
        Horizontal label offsets in points.
    observed_label, predicted_label : str
        Names of the upper and lower half.
    """
    observed = table[table.intensity > 0]
    # The coverage annotation occupies the space above the observed peak labels.
    ax.set_ylim(*((-1.5, 1.5) if sequence is None else (-1.4, 2.2)))
    ax.set_xlim(0, 1.08 * table.mz.max())
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    for column, sign in (("intensity", 1), ("predicted_intensity", -1)):
        for series, group in table.groupby("series"):
            ax.vlines(group.mz, 0, sign * group[column], colors=ION_COLORS[series], linewidth=LW["large"])
    if sequence is not None:
        draw_sequence_coverage(ax, sequence, observed)
    ax.set_yticks([1.0, 0.5, 0, -0.5, -1.0])
    ax.set_yticklabels(["1.0", "0.5", "0", "\u22120.5", "\u22121.0"])
    ax.set_ylabel("intensity (a.u.)")
    ax.annotate(observed_label, (0.02, 0.98), xycoords="axes fraction", ha="left", va="top")
    ax.annotate(
        predicted_label,
        (0.98, 0.03),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
    )
    draw_fragment_labels(ax, observed, label_offsets)


def draw_spectrum(
    ax: plt.Axes, peaks: pd.DataFrame, fragments: pd.DataFrame, sequence: str, label_offsets: dict[str, float]
) -> list[Artist]:
    """Draw a measured spectrum with its assigned b and y fragments coloured, labelled and marked on the sequence.

    Parameters
    ----------
    ax : plt.Axes
        Spectrum axes.
    peaks : pd.DataFrame
        Every measured peak's ``mz`` and ``intensity``, normalized to the tallest peak.
    fragments : pd.DataFrame
        Assigned fragments with ``series``, ``number``, ``charge``, ``mz`` and ``intensity``.
    sequence : str
        Displayed peptide spelling.
    label_offsets : dict of str to float
        Horizontal label offsets in points, keyed by formatted ion label.

    Returns
    -------
    list of Artist
        The sequence-coverage artists, which :func:`fit_spectrum_headroom` keeps clear of the peaks.
    """
    ax.vlines(peaks.mz, 0, peaks.intensity, colors=MUTED, linewidth=LW["small"])
    for series, group in fragments.groupby("series"):
        ax.vlines(group.mz, 0, group.intensity, colors=ION_COLORS[series], linewidth=LW["large"])
    ax.set_xlim(0, 1.08 * peaks.mz.max())
    ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xlabel("m/z")
    ax.set_ylabel("intensity (a.u.)")
    draw_fragment_labels(ax, fragments, label_offsets)
    return draw_sequence_coverage(ax, sequence, fragments)


def fit_spectrum_headroom(ax: plt.Axes, coverage: Sequence[Artist] = ()) -> None:
    """Raise the intensity axis until the tallest peak and every peak label fit below a ceiling.

    Parameters
    ----------
    ax : plt.Axes
        Placed spectrum axes with intensities from 0 to 1 and peak labels drawn as annotations.
    coverage : sequence of Artist
        Sequence-coverage artists from :func:`draw_spectrum`, whose lowest edge sets the ceiling;
        without them the ceiling is the top of the axes.
    """
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    gap = FRAGMENT_LABEL_SIZE / 3 * ax.figure.dpi / PT_PER_INCH
    ceiling = min((artist.get_window_extent(renderer).y0 - gap for artist in coverage), default=ax.bbox.y1)
    room = ceiling - ax.bbox.y0
    rises = [
        (float(label.xy[1]), label.get_window_extent(renderer).y1 - ax.transData.transform(label.xy)[1])
        for label in ax.texts
        if isinstance(label, Annotation)
    ]
    ax.set_ylim(0, max(value * ax.bbox.height / (room - rise) for value, rise in [(1.0, 0.0), *rises]))


def parse_fragment_label(label: str) -> tuple[str, int, int]:
    """Split the toolkit's fragment label into its annotation fields.

    Parameters
    ----------
    label : str
        Fragment label such as ``b2(+1)``.

    Returns
    -------
    tuple of str, int, int
        Series, fragment number and charge.
    """
    series = label[0]
    number, charge = label[1:-1].split("(+")
    return series, int(number), int(charge)


def draw_mass_errors(ax: plt.Axes, fragments: pd.DataFrame, xlim: tuple[float, float]) -> None:
    """Draw fragment mass errors at the chromatographic apex.

    Parameters
    ----------
    ax : plt.Axes
        Mass-error axes.
    fragments : pd.DataFrame
        Fragment labels, library m/z and apex ppm errors.
    xlim : tuple of float
        Spectrum m/z limits shared with the mirror.
    """
    for label, mz, ppm in zip(fragments.fragment, fragments.library_mz, fragments.apex_ppm, strict=True):
        series, _, _ = parse_fragment_label(label)
        ax.scatter([mz], [ppm], color=ION_COLORS[series], s=plot_settings.marker_areas["small"])
    ax.axhline(0, color=MUTED, linewidth=LW["small"], linestyle="--")
    ax.set_xlim(*xlim)
    largest = float(fragments.apex_ppm.abs().max())
    step = max(5, 10 * math.floor(largest / 10))
    extent = max(5, largest) * 1.15
    ax.set_ylim(-extent, extent)
    ax.set_yticks([-step, 0, step])
    ax.set_yticklabels([f"\u2212{step}", "0", str(step)])
    ax.set_xlabel("m/z")
    ax.set_ylabel("ppm")


def draw_chromatograms(ax: plt.Axes, xic: pd.DataFrame, fragments: pd.DataFrame, legend: dict) -> None:
    """Plot fragment elution profiles in m/z order.

    Parameters
    ----------
    ax : plt.Axes
        Chromatogram axes.
    xic : pd.DataFrame
        Retention time in minutes and one column per fragment label.
    fragments : pd.DataFrame
        Fragment labels and library m/z values.
    legend : dict
        Configured legend placement and column count.
    """
    mz = dict(zip(fragments.fragment, fragments.library_mz, strict=True))
    ordered = sorted(xic.columns[1:], key=mz.__getitem__)
    for column, color in zip(ordered, xic_colors(len(ordered)), strict=True):
        ax.plot(
            xic.rt_min,
            xic[column] / 1e4,
            color=color,
            alpha=0.9,
            label=ion_label(*parse_fragment_label(column)),
        )
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("intensity (10⁴)")
    ax.legend(
        **legend,
        **plot_settings.legend["compact"],
    )


def prepare_mirror(fragments: pd.DataFrame) -> pd.DataFrame:
    """Normalize measured and predicted fragment intensities separately.

    Parameters
    ----------
    fragments : pd.DataFrame
        Extraction table with fragment labels, library m/z, observed intensity and
        predicted intensity.

    Returns
    -------
    pd.DataFrame
        A copy retaining the measured evidence, with parsed annotations and each
        intensity vector normalized by its own maximum.
    """
    table = fragments.rename(columns={"library_mz": "mz", "observed_intensity": "intensity"}).copy()
    table[["series", "number", "charge"]] = [parse_fragment_label(label) for label in table.fragment]
    for column in ("intensity", "predicted_intensity"):
        table[column] /= table[column].max()
    return table


def draw_evidence(  # noqa: PLR0913
    axes: dict[str, plt.Axes],
    fragments: pd.DataFrame,
    xic: pd.DataFrame,
    sequence: str | None,
    title: str,
    layout: dict,
    *,
    observed_label: str = "DIA",
    predicted_label: str = "AlphaPeptDeep predicted",
) -> None:
    """Draw one extraction as a mirror, its fragment mass errors and its elution profiles.

    Parameters
    ----------
    axes : dict[str, plt.Axes]
        ``"mirror"``, ``"ppm"`` and ``"xic"`` axes; ``"ppm"`` shares the mirror's x axis.
    fragments : pd.DataFrame
        Fragments as :func:`draw_mirror`, :func:`draw_mass_errors` and :func:`draw_chromatograms`
        read them. Fragments without observed signal appear in the predicted half only.
    xic : pd.DataFrame
        Retention time in minutes and one column per extracted fragment; only fragments in
        ``fragments`` are drawn.
    sequence : str or None
        Peptide sequence for the coverage annotation, or ``None`` when the figure shows the
        coverage elsewhere.
    title : str
        Mirror title.
    layout : dict
        ``fragment_label_offsets_pt`` and ``xic_legend`` placement.
    observed_label, predicted_label : str
        Names of the upper and lower half of the mirror.
    """
    mirror = axes["mirror"]
    draw_mirror(
        mirror,
        prepare_mirror(fragments),
        sequence,
        layout["fragment_label_offsets_pt"],
        observed_label=observed_label,
        predicted_label=predicted_label,
    )
    observed = fragments[fragments.observed_intensity > 0]
    mirror.tick_params(labelbottom=False)
    mirror.set_title(title)
    draw_mass_errors(axes["ppm"], observed, mirror.get_xlim())
    draw_chromatograms(axes["xic"], xic.loc[:, ["rt_min", *observed.fragment]], observed, layout["xic_legend"])
