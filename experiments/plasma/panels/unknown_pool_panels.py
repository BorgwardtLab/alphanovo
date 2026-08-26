"""Render the unexplained-pool panels for the 18-donor plasma holdout cohort.

Each Typer command emits one unlettered ``.pdf`` and ``.png`` panel into
``runs/plasma/panels/unknown``:

``explanation-ladder``
    How far each unexplained peptide sits from the nearest searched source -- spelled outright,
    spelled after one mass-equivalent substitution, or one to three substitutions away -- beside
    the pseudo-reversed pool that fixes length, composition and cleavage residue.
``anchor-threshold``
    The pool cut by longest exact run, which is where the null stops being able to follow, and the
    proteins the anchored peptides sit on.
``mass-shift``
    The mass shift of the single substitution separating a peptide from the reference proteome,
    annotated only where a curated modification of that mass can occur on that residue.
``distance-profile``
    Substitution distance to the reference, to the donor repertoires and to the nearest source of
    any kind, at equal mismatch budget.
``source-reach``
    How far into the pool each searched database reaches, beside its own coincidence rate.
``protein-census``
    Which proteins the peptides within three substitutions misread.
``reassignment-null``
    The two source classes the origin donut's outer ring reassigns to, each beside the count the
    pseudo-reversed pool reaches in the same class.
``public-evidence``
    How many of the peptides anyone else has ever observed.
``composition``
    Residue composition against the reference-matching peptides, in percentage points.
``anchor-families`` and ``misread-family``
    One correctly-read protein region and the many different wrong completions it produced.

Inputs are the tables written by ``unknown_pool.py ladder``; the panels never recompute an
assignment, so the on-figure numbers are exactly the numbers in those tables.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import (
    PANEL_TITLE_PAD_PT,
    create_figure,
    create_legend_figure,
    set_panel_title,
)
from alphanovo.utils.near_match import ProteinText, anchor_coverage, build_protein_text, nearest
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CHANCE_COLOR,
    IG_PUBLIC_COLOR,
    LADDER_DIR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    UNEXPLAINED_COLOR,
    VARIANT_COLOR,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.panel_style import (
    DEFAULT_OUT_DIR as PLASMA_PANEL_DIR,
)
from experiments.plasma.unknown_pool import (
    ANCHOR_RUN_MIN,
    CATEGORIES,
    CLAIM_UNRESOLVED,
    MAX_MISMATCH,
    REASSIGNMENT_CLASSES,
    categorise,
    read_fasta,
    reassignment_counts,
)

mpl.use("Agg")

app = typer.Typer(add_completion=False)

FONT_SMALL = plot_settings.font_sizes["small"]
LINE_SMALL = plot_settings.linewidths["small"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_LARGE = plot_settings.linewidths["large"]

# The manuscript gallery refuses to build when its directory holds a panel it does not know
# about, so this series writes to a subdirectory of its own.
DEFAULT_OUT_DIR = PLASMA_PANEL_DIR / "unknown"
# The pool these panels dissect is exactly the "Unexplained" wedge of the main figure's origin
# donut, so it carries that wedge's grey. It used to borrow `IG_PUBLIC_COLOR`, which now means IG
# public and nothing else; reusing it here would have put two meanings on one teal the moment a
# pool panel joined the composite. Grey against the purple decoy also keeps the only contrast
# these panels exist to show -- observed versus its pseudo-reversed null -- on two unshared hues.
OBSERVED_COLOR = UNEXPLAINED_COLOR
DECOY_COLOR = CHANCE_COLOR
GLYCINE_DA = 57.02146
SHIFT_BIN_DA = 0.02
SHIFT_WINDOW_DA = 60.0
ANNOTATION_MIN_COUNT = 10
# Six categories, each drawing an observed bar over a null bar and printing both counts beside
# them: twelve lines of 5 pt text, which is what the height of one composite cell holds in a
# single column.
LADDER_BAR_HEIGHT = 0.36
LADDER_BAR_OFFSET = 0.19
# Every count axis in this series is logarithmic, and these are its shared parts. Counts run from a
# handful to tens of thousands: on a linear axis bounded by the largest bar, a row holding a few
# hundred peptides is thinner than the 0.25 pt hairline this figure is allowed and disappears
# outright. The log axis also makes the quantity these panels argue about additive -- a claim is a
# ratio of observed to null, and equal ratios become equal distances. What it costs is absolute
# magnitude, so every bar keeps its printed count and every axis label says the scale is
# logarithmic.
LADDER_FLOOR = 1.0
# Multiplicative, because a fixed gap in data units is a different gap at every decade.
LADDER_LABEL_GAP = 1.32
# Room for the widest count label, which is about half a decade of the column at 5 pt.
LADDER_HEADROOM = 4.0
LADDER_TICKS = (1, 10, 100, 1_000, 10_000)
# Callout height above the baseline, as a fraction of the axes, alternating so that two
# modifications a couple of Da apart never land on the same line.
CALLOUT_LEVELS = (0.97, 0.66)
# Beyond this fraction of the window a centred callout would run off the canvas, so it is
# anchored on its inner edge and grows back towards the middle.
CALLOUT_EDGE_FRACTION = 0.72
SOURCES = (
    ("Reference", "reference_mismatches", CANONICAL_COLOR),
    ("Repertoires", "repertoire_mismatches", VARIANT_COLOR),
    ("Nearest of any", "distance", OBSERVED_COLOR),
)
# Short names, because this axis is a label column inside half a double column and every character
# of it comes off the bars. The full identity of each database is in the summary JSON the panel
# reads, not in its tick label.
SOURCE_LABELS = (
    ("observed_plasma", "Public plasma data", 0),
    ("repertoire", "Donor repertoires", 1),
    ("reference", "Reference proteome", 1),
    ("isoform_chess", "CHESS isoforms", 0),
    ("contaminant_curated", "Curated contaminants", 0),
    ("ig_germline", "IG germline", 0),
    ("contaminant_uniprot", "Contaminant proteomes", 0),
    ("ncorf_nuorfdb", "Non-canonical ORFs", 0),
)
# Rows in `protein-census`, chosen against its cell rather than carried over from the tall one it
# replaced, which held 28. The short wide cell leaves 93.9 pt of axes once the one-line header and
# the two-line x label are placed; at 12 rows that is a 7.83 pt pitch for a gene symbol whose 5 pt
# ink is 5.0 pt tall, so every label keeps half its own height clear of its neighbours. Thirteen
# rows fit the same band at a 7.22 pt pitch, which starts closing that gap, and sixteen at 5.87 pt
# render as one solid block. Every row at this depth is still a gene symbol: the first entry whose
# record carries no `GN=` field for `_gene_symbol` to read is rank 29, a PeptideAtlas accession.
CENSUS_TOP = 12
ANCHOR_LENGTH = 7
ANCHOR_MIN_MEMBERS = 8
FAMILY_TOP = 12
FAMILY_MEMBERS = 16
# The run `misread-family` shades as one block: this panel's drawing unit, not a threshold any
# analysis reads.
FAMILY_RUN_MIN = 5
# The claims the origin donut's outer ring makes, in the ring's own order. `CLAIM_UNRESOLVED` is
# absent by construction: it is what no class reached, so it asserts nothing that a scrambled pool
# could be asked to match, and it stays in the donut. The three tuples are zipped strictly, so a
# class added upstream raises here rather than rendering a panel with a claim missing.
CLAIMED_CLASSES = tuple(name for name in REASSIGNMENT_CLASSES if name != CLAIM_UNRESOLVED)
# Two lines each, because this axis is a label column in a 60.4 mm cell and every character of it
# comes off the bars, while the cell holds only two rows and has the height to spare.
CLAIM_LABELS = ("Reference\nproteome", "Donor\nrepertoires")
# The ring's own fills, so a wedge and the bar that defends it are one colour.
CLAIM_COLORS = (CANONICAL_COLOR, IG_PUBLIC_COLOR)
# Row geometry in row units. A row is a bar plus the band under it that carries the null's count,
# so that band is what sets the bar height; the mark overhangs the bar top and bottom so it reads
# as a mark across the bar rather than a notch out of it.
CLAIM_BAR_HEIGHT = 0.42
CLAIM_MARK_HALF = 0.3
CLAIM_CAPTION_BAND = 0.55
# Clearance between the mark's foot and its count, in points, because the count is absolute-sized.
CLAIM_CAPTION_PAD_PT = 1.0
DEFAULT_REFERENCE_FASTA = Path(
    "/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/"
    "03_DIANN_output/20230606_Human_SwissProt_Isoforms_FASTA.fasta"
)


def _load(ladder_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the observed and decoy ladder tables."""
    observed = pd.read_parquet(ladder_dir / "unknown_ladder.parquet")
    decoy = pd.read_parquet(ladder_dir / "unknown_ladder_decoy.parquet")
    assert len(observed) == len(decoy), (len(observed), len(decoy))
    return observed, decoy


def _gene_symbol(entries: pd.Series) -> pd.Series:
    """Return the gene symbol naming each FASTA entry.

    Entries arrive as ``sp|P02768|ALBU_HUMAN Albumin OS=Homo sapiens GN=ALB``, which no cell this
    size can hold. The ``GN=`` field names the gene where the FASTA carries one; otherwise the
    entry name after the last pipe is taken up to its species suffix.

    Parameters
    ----------
    entries : pandas.Series
        FASTA headers, one per peptide.

    Returns
    -------
    pandas.Series
        Gene symbol per row, indexed like ``entries``.
    """
    text = entries.astype(str)
    fallback = text.str.rsplit("|", n=1).str[-1].str.split().str[0].str.split("_").str[0]
    return text.str.extract(r"GN=(\S+)")[0].fillna(fallback)


def _count_tick(value: float, _position: int) -> str:
    """Return a decade tick as a peptide count, thousands abbreviated."""
    return f"{value / 1000:.0f}k" if value >= 1000 else f"{value:.0f}"


def _style(ax: Axes) -> None:
    """Apply the shared spine, tick and colour treatment."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(LINE_MEDIUM)
        ax.spines[side].set_color(TEXT_COLOR)
    ax.tick_params(labelsize=TICK_LABEL_SIZE, colors=TEXT_COLOR, width=LINE_MEDIUM, length=1.6, pad=1.2)


def _set_header(ax: Axes, title: str) -> None:
    """Set the panel header on the axes, which is where a layout can reserve a band for it.

    ``tight_layout`` only reserves a top band for a title that is already on the axes, and the
    composite's pinning measures the same artist when it sizes a cell's top band, so the header is
    set by whatever draws the panel and moved later by whoever owns the figure. An axes-level title
    also travels with its cell, which the figure-anchored placement below cannot do.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes carrying the header. In a multi-column panel this is the leftmost one, because the
        composite stamps one letter per panel file.
    title : str
        Header text; newlines give a multi-line header whose lines share the inset.
    """
    ax.set_title(title, loc="left", fontsize=TITLE_SIZE, color=TEXT_COLOR, pad=PANEL_TITLE_PAD_PT)


def _place_header(fig: Figure, ax: Axes, *, pad: float) -> None:
    """Lay a single-panel figure out and move its header to the figure-wide title inset.

    ``set_panel_title`` anchors the header's left edge to the figure, so it has to run once the
    axes box is final and it belongs to a figure carrying one panel: on a shared page every
    header it placed would stack at the same page margin. Each order fails on its own -- laying
    out without the header runs it off the canvas, placing it first measures it against an axes
    box that then moves -- so the text is set for the band to be sized from and placed once the
    band exists. The text comes off the axes rather than from the caller, so the panel names its
    header exactly once, where it draws it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding ``ax``, and no other panel.
    ax : matplotlib.axes.Axes
        Axes whose header is already set.
    pad : float
        ``tight_layout`` padding, in multiples of the default font size.
    """
    fig.tight_layout(pad=pad)
    set_panel_title(fig, ax, ax.get_title(loc="left"), fontsize=TITLE_SIZE, color=TEXT_COLOR)


def _finish_layout(fig: Figure, ax: Axes, title: str, *, pad: float) -> None:
    """Set a standalone panel's header and place it, for a panel drawn in its own command.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding ``ax``.
    ax : matplotlib.axes.Axes
        Axes carrying the header.
    title : str
        Header text; newlines give a multi-line header whose lines share the inset.
    pad : float
        ``tight_layout`` padding, in multiples of the default font size.
    """
    _set_header(ax, title)
    _place_header(fig, ax, pad=pad)


# Clearance between the widest trailing label and the axis end, as a fraction of the axis span. Not
# a guess about the label: it is the gap that keeps a glyph off the spine once the label itself has
# been measured.
LABEL_CLEARANCE = 0.02


def _keep_out_of_layout(labels: list[Text]) -> list[Text]:
    """Return the same labels, hidden from the layout that ``_fit_trailing_labels`` fits them into.

    Otherwise the pair reserves the same room twice. A trailing label overhangs its bar, so it is
    part of the axes' tight bounding box and ``tight_layout`` shrinks the axes box to hold it; the
    fit then grows the x limit until the label sits inside the axes, and the band the layout
    reserved is left empty. On the reshaped census that band was 19 pt of a 171 pt canvas, which is
    the difference between an ink box filling 0.88 of the width and one filling 0.98.

    Parameters
    ----------
    labels : list of matplotlib.text.Text
        Trailing labels, before the layout runs.

    Returns
    -------
    list of matplotlib.text.Text
        The same list, for the caller to keep for the fit.
    """
    for label in labels:
        label.set_in_layout(False)
    return labels


def _fit_trailing_labels(fig: Figure, ax: Axes, labels: Sequence[Text]) -> None:
    """Grow the x axis until every trailing count label and x tick label fits inside it.

    A multiplier on the data maximum cannot do this. The labels are absolute-sized, so the room one
    needs is set by its digit count and the axis width in millimetres, not by the value it sits
    beside; the same multiplier that holds a three-digit count lets a five-digit one through the
    canvas edge, which is what ``save_panel``'s edge guard then rejects. The x tick labels are
    held to the same constraint: a fixed decade locator puts its last tick wherever the data
    reaches, and the first dataset whose top count crosses a decade parks that tick at the spine
    with half its label past the canvas.

    The limit is solved, not measured twice. A label's width is a fixed fraction of the axis, and
    its anchor sits at a fraction the axis' own scale fixes, so growing the limit slides the anchor
    left. Reading the drawn label's far edge back into data units and stopping there therefore
    under-grows a logarithmic axis -- the edge was measured on the very scale the growth changes --
    and the widest label still ends outside the spine. In the units the axis draws in
    (``ax.transScale``, identity when the axis is linear) the limit that leaves the far edge one
    clearance inside the axis is exact in a single pass on either scale.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding ``ax``, drawn once so the labels have extents.
    ax : matplotlib.axes.Axes
        Axes whose upper x limit is grown.
    labels : Sequence of matplotlib.text.Text
        The trailing labels that have to fit.

    Raises
    ------
    RuntimeError
        If a label is wider than the axis it sits in, which no limit can fix.
    """
    if not labels:
        return
    fig.canvas.draw()
    width = ax.get_window_extent().width
    scaled = ax.transScale
    to_data = ax.transData.inverted()
    lower, upper = ax.get_xlim()
    scaled_lower, fitted = (float(scaled.transform((value, 0.0))[0]) for value in (lower, upper))
    for label in labels:
        box = label.get_window_extent()
        room = width - box.width - width * LABEL_CLEARANCE
        if room <= 0:
            raise RuntimeError(f"trailing label {label.get_text()!r} is wider than its {width:.0f} px axis")
        anchor = float(scaled.transform((to_data.transform((box.x0, 0.0))[0], 0.0))[0])
        fitted = max(fitted, scaled_lower + (anchor - scaled_lower) * width / room)

    # Ticks are centred on a fixed data value, so their anchor is the tick itself and the width
    # past it is half the label. Growing the limit pulls a tick inward but can also bring the next
    # fixed tick into range, so the pass is repeated until the limit stops moving; the budget
    # mirrors the panel family's pin passes.
    for _ in range(4):
        ax.set_xlim(lower, float(scaled.inverted().transform((fitted, 0.0))[0]))
        fig.canvas.draw()
        grown = fitted
        for tick_value, tick_label in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True):
            anchor = float(scaled.transform((tick_value, 0.0))[0])
            if not tick_label.get_text() or anchor <= scaled_lower or anchor > fitted:
                continue
            half = tick_label.get_window_extent().width / 2
            room = width - half - width * LABEL_CLEARANCE
            if room <= 0:
                raise RuntimeError(f"tick label {tick_label.get_text()!r} is wider than its {width:.0f} px axis")
            grown = max(grown, scaled_lower + (anchor - scaled_lower) * width / room)
        if grown == fitted:
            return
        fitted = grown
    raise RuntimeError("x limit did not settle while fitting tick labels")


def _reanchor_callouts(fig: Figure, ax: Axes, callouts: Sequence[Annotation], shifts: Sequence[float]) -> None:
    """Lean every callout away from a neighbour whose leader line it would straddle.

    Two curated modifications can sit two Da apart, which at this width is a fraction of one
    label. Alternating heights keeps such a pair from sharing a line, but a centred label still
    reaches across its neighbour's leader line, so each label that does is re-anchored on the far
    side of its own peak. The overlap is measured on the drawn text rather than assumed from a Da
    threshold, which would go stale the moment the annotated set changes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding the callouts; drawn once before and once after re-anchoring.
    ax : matplotlib.axes.Axes
        Axes the callouts annotate.
    callouts : Sequence[matplotlib.text.Annotation]
        Callouts in the same order as ``shifts``.
    shifts : Sequence[float]
        Mass shift each callout points at, in Da.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for index, callout in enumerate(callouts):
        # Annotation.get_window_extent unions the text with its leader line; the text box alone is
        # what Matplotlib itself reads through the base class.
        box = Text.get_window_extent(callout, renderer)
        left, right = to_data.transform([(box.x0, 0.0), (box.x1, 0.0)])[:, 0]
        crossed = [shift for other, shift in enumerate(shifts) if other != index and left < shift < right]
        if crossed:
            callout.set_ha("right" if crossed[0] > shifts[index] else "left")
    fig.canvas.draw()


@dataclass(frozen=True)
class ExplanationLadder:
    """The pool's distance to the nearest searched source, beside its pseudo-reversed null."""

    counts: np.ndarray
    nulls: np.ndarray
    total: int


def load_explanation_ladder(ladder_dir: Path = LADDER_DIR) -> ExplanationLadder:
    """Count the pool and its null by distance to the nearest searched source.

    Parameters
    ----------
    ladder_dir : pathlib.Path
        Directory written by ``unknown_pool ladder``.

    Returns
    -------
    ExplanationLadder
        Observed and null count per :data:`CATEGORIES` entry, and the pool the rows divide.
    """
    observed, decoy = _load(ladder_dir)
    return ExplanationLadder(
        counts=categorise(observed).to_numpy(), nulls=categorise(decoy).to_numpy(), total=len(observed)
    )


def draw_explanation_ladder(ax: Axes, counts: np.ndarray, nulls: np.ndarray, total: int) -> None:
    """Draw how far the unexplained pool sits from the nearest searched source.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Rows run top down in :data:`CATEGORIES` order.
    counts : numpy.ndarray
        Observed peptide count per :data:`CATEGORIES` entry.
    nulls : numpy.ndarray
        The same counts measured on the pseudo-reversed pool.
    total : int
        Unexplained peptides the rows divide, named by the x label.
    """
    positions = np.arange(len(CATEGORIES))[::-1]
    ax.barh(positions + LADDER_BAR_OFFSET, counts, height=LADDER_BAR_HEIGHT, color=OBSERVED_COLOR, linewidth=0)
    ax.barh(positions - LADDER_BAR_OFFSET, nulls, height=LADDER_BAR_HEIGHT, color=DECOY_COLOR, linewidth=0)
    for position, value, null in zip(positions, counts, nulls, strict=True):
        rows = ((LADDER_BAR_OFFSET, value, OBSERVED_COLOR), (-LADDER_BAR_OFFSET, null, DECOY_COLOR))
        for offset, count, color in rows:
            ax.text(
                max(count, LADDER_FLOOR) * LADDER_LABEL_GAP,
                position + offset,
                f"{count:,}",
                va="center",
                ha="left",
                fontsize=FONT_SMALL,
                color=color,
            )
    ax.set_yticks(positions, list(CATEGORIES))
    ax.set_ylim(positions.min() - 0.6, positions.max() + 0.6)
    # Bars are drawn from zero and clipped at the floor: counts are integers, so a bar that starts
    # at the spine and a bar that starts at one are the same bar, and a category the null never
    # reaches draws nothing while still printing its 0.
    ax.set_xscale("log")
    # The null outruns the observed count in the last category, so both bound the axis, and the
    # headroom is a factor rather than a margin because the axis is logarithmic.
    ax.set_xlim(LADDER_FLOOR, max(int(counts.max()), int(nulls.max())) * LADDER_HEADROOM)
    ax.xaxis.set_major_locator(FixedLocator(LADDER_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(_count_tick))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(f"Peptides of {total:,}, log scale", fontsize=X_LABEL_SIZE)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    # One short header, left-aligned like every other panel in the composite. The grey/magenta
    # gloss the second line used to carry now lives in the shared pool legend strip, so repeating
    # it here spent a line of a 45.75 mm cell on the key twice.
    _set_header(ax, "Distance to nearest source")


@app.command("explanation-ladder")
def explanation_ladder(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw how far the unexplained pool sits from the nearest searched source."""
    ladder = load_explanation_ladder(ladder_dir)

    # 0.25 height (45.75 mm) matches the main figure's other rows exactly, so this row does not
    # make the stack taller than the grid it joins. Two of these tile the 183 mm double column.
    fig, axes = create_figure(figsize=("0.5", "0.25"))
    ax = axes.next()
    draw_explanation_ladder(ax, ladder.counts, ladder.nulls, ladder.total)
    _place_header(fig, ax, pad=0.5)
    save_panel(fig, out_dir, "unknown_explanation_ladder")


# Where the null stops being able to follow a misread, measured on this pool. Expanding the queries
# into mass-equivalent variants moved that point: the null now reaches a run of 8 for 50.3% of its
# 26,830 peptides and 9 for 8.5%, but only 201 reach 10 and 12 reach 11. The bands below cut the
# pool at ANCHOR_RUN_MIN so the panel shows that collapse rather than hiding it inside a band, which
# is the evidence for keying the residue on a contiguous run of that length.
RUN_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("\u2264 7", 0, 8),
    ("8\u20139", 8, ANCHOR_RUN_MIN),
    ("10\u201312", ANCHOR_RUN_MIN, 13),
    ("\u2265 13", 13, None),
)
CENSUS_ENTRIES = 6


def _run_columns(frame: pd.DataFrame) -> list[str]:
    """Return the ladder frame's per-source longest-run columns, the repertoires included."""
    columns = [column for column in frame.columns if column.endswith("_longest_run")]
    if not columns:
        raise ValueError("ladder frame carries no longest-run columns")
    return columns


def _in_band(runs: pd.Series, low: int, high: int | None) -> pd.Series:
    """Return the mask for one run-length band, open on the right when ``high`` is ``None``."""
    return runs >= low if high is None else (runs >= low) & (runs < high)


def _anchor_entry(frame: pd.DataFrame) -> pd.Series:
    """Return the protein entry carrying each peptide's longest exact run.

    The donor repertoires are left out of the argmax: their records are content-hash headers
    carrying no usable name, so a peptide whose longest run sits in a repertoire is named by the
    best protein database instead. The entry is empty when the run was seeded by a capped window,
    which can only happen at a run of seven or shorter, so those rows carry no name and every
    caller drops them.

    Parameters
    ----------
    frame : pandas.DataFrame
        Ladder table carrying the per-database longest-run and entry columns.

    Returns
    -------
    pandas.Series
        FASTA header per row, empty where the run has no named entry, indexed like ``frame``.
    """
    run_columns = [column for column in _run_columns(frame) if column != "repertoire_longest_run"]
    entry_columns = [column.replace("_longest_run", "_entry") for column in run_columns]
    # One take-along rather than a row-wise .iloc: the loop it replaces materialised every column
    # of a row as an object Series once per peptide to read one label out of it.
    best = frame[run_columns].to_numpy().argmax(axis=1)
    entries = frame[entry_columns].to_numpy(dtype=object)[np.arange(len(frame)), best]
    return pd.Series(entries, index=frame.index, dtype="object")


@app.command("anchor-threshold")
def anchor_threshold(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Cut the pool by longest exact run and name the proteins the anchored peptides sit on.

    The residue this series argues about is the intersection of no window within
    :data:`MAX_MISMATCH` and a longest run under :data:`ANCHOR_RUN_MIN`, so this panel is the
    evidence for that run threshold: it shows where the pseudo-reversed null stops being able to
    follow. The run read here is the stored pool-level ``longest_run``, the maximum over every
    searched source with the donor repertoires included.
    """
    observed, decoy = _load(ladder_dir)
    if observed.empty or decoy.empty:
        raise ValueError("the ladder holds no peptides to dissect")
    runs = observed["longest_run"]
    null_runs = decoy["longest_run"]

    fig, axes = create_figure(figsize=("0.5", "0.25"), ncols=2)
    run_ax = axes.next()
    positions = np.arange(len(RUN_BANDS))[::-1]
    observed_counts = [int(_in_band(runs, low, high).sum()) for _, low, high in RUN_BANDS]
    null_counts = [int(_in_band(null_runs, low, high).sum()) for _, low, high in RUN_BANDS]
    # Shares, not counts: the null pool is the same size as the observed one here, but reading the
    # split as a percentage is what makes the null's two-peptide tail at 11 legible next to a band
    # that holds a third of the pool.
    observed_share = 100 * np.asarray(observed_counts) / len(observed)
    null_share = 100 * np.asarray(null_counts) / len(decoy)
    run_ax.barh(positions + 0.19, observed_share, height=0.36, color=OBSERVED_COLOR, linewidth=0)
    run_ax.barh(positions - 0.19, null_share, height=0.36, color=DECOY_COLOR, linewidth=0)
    trailing: list[Text] = []
    for offset, band_counts, band_shares, color in (
        (0.19, observed_counts, observed_share, OBSERVED_COLOR),
        (-0.19, null_counts, null_share, DECOY_COLOR),
    ):
        trailing += _keep_out_of_layout(
            [
                run_ax.text(share + 1.4, position + offset, f"{count:,}", va="center", fontsize=FONT_SMALL, color=color)
                for position, count, share in zip(positions, band_counts, band_shares, strict=True)
            ]
        )
    run_ax.set_yticks(positions, [label for label, _, _ in RUN_BANDS])
    run_ax.set_ylim(positions.min() - 0.6, positions.max() + 0.6)
    run_ax.set_xlim(0, max(observed_share.max(), null_share.max()))
    # One line, not two: this is a horizontal bar chart, so height is what the four bands have to
    # spare and width is what they do not. Wrapping the label buys nothing and costs the axis the
    # width of a whole line. That the run now spans the repertoires too is a property of the column,
    # stated in the docstring and the caption rather than spent on the axis.
    run_ax.set_ylabel("Longest exact run", fontsize=Y_LABEL_SIZE)
    run_ax.set_xlabel(f"Share of the {len(observed):,} (%)", fontsize=X_LABEL_SIZE)
    _style(run_ax)

    census_ax = axes.next()
    anchored = observed.loc[runs >= ANCHOR_RUN_MIN]
    entries = _anchor_entry(anchored)
    # A run seeded by a capped window carries no entry, so it can name no protein; the census and
    # its denominator both drop those rather than counting them against a protein they never named.
    named = entries[entries.astype(bool)]
    census = _gene_symbol(named).value_counts().head(CENSUS_ENTRIES)
    census_positions = np.arange(len(census))[::-1]
    # The bar categories are proteins, so they carry the reference proteome's slate. Not the pool
    # grey: side by side with the run bands in the same panel the two were one colour, and a
    # fourth neutral to separate them would have collided with the donut's wedges instead.
    census_ax.barh(census_positions, census.to_numpy(), height=0.72, color=CANONICAL_COLOR, linewidth=0)
    census_labels = _keep_out_of_layout(
        [
            census_ax.text(
                value + len(named) * 0.012,
                position,
                f"{100 * value / len(named):.0f}%",
                va="center",
                fontsize=FONT_SMALL,
                color=TEXT_COLOR,
            )
            for position, value in zip(census_positions, census.to_numpy(), strict=True)
        ]
    )
    census_ax.set_yticks(census_positions, census.index.tolist())
    census_ax.set_xlim(0, float(census.max()))
    census_ax.set_xlabel(f"Peptides of the {len(named):,} named anchors", fontsize=X_LABEL_SIZE)
    _style(census_ax)

    # One header for the letter, covering both halves, and it goes on the left axis because the
    # composite stamps one letter per panel file: the left axis already names its own y ("Longest
    # exact run") and the right one's ticks are protein symbols over a stated denominator, so
    # neither half needs a title of its own. Layout first, then fit: the layout places both axes
    # from their tick labels' extents, and fitting afterwards only grows each x limit, which moves
    # the trailing counts inward without moving the axes.
    _finish_layout(fig, run_ax, "Anchor runs and their proteins", pad=1.4)
    _fit_trailing_labels(fig, run_ax, trailing)
    _fit_trailing_labels(fig, census_ax, census_labels)
    save_panel(fig, out_dir, "unknown_anchor_threshold")
    logger.info(
        "Anchor threshold: {:,} of {:,} carry a run >= {} ({:.1f}%), null {:.1f}%; top protein {} at {:.0f}%",
        len(anchored),
        len(observed),
        ANCHOR_RUN_MIN,
        100 * len(anchored) / len(observed),
        100 * (null_runs >= ANCHOR_RUN_MIN).mean(),
        census.index[0],
        100 * census.iloc[0] / len(anchored),
    )


@app.command("pool-legend")
def pool_legend(
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw the observed-versus-null colour key both composite pool panels read against."""
    # One key for the pair: they encode the same two things, and neither can hold an inline legend
    # at 45.75 mm without covering its own bars. The grey is the origin donut's "Unexplained"
    # wedge, because the pool these panels dissect is that wedge.
    save_panel(
        create_legend_figure(
            (
                Rectangle((0, 0), 1, 1, color=OBSERVED_COLOR, label="Observed peptides"),
                Rectangle((0, 0), 1, 1, color=DECOY_COLOR, label="Pseudo-reversed null"),
            ),
            ncols=2,
        ),
        out_dir,
        "unknown_pool_legend",
    )


@app.command("mass-shift")
def mass_shift(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw the mass shift of the one substitution separating a peptide from the reference."""
    observed, decoy = _load(ladder_dir)
    hits = observed.loc[observed["reference_mismatches"] == 1].dropna(subset=["reference_mass_shift"])
    nulls = decoy.loc[decoy["reference_mismatches"] == 1].dropna(subset=["reference_mass_shift"])
    edges = np.arange(-SHIFT_WINDOW_DA, SHIFT_WINDOW_DA + SHIFT_BIN_DA, SHIFT_BIN_DA)
    counts, _ = np.histogram(hits["reference_mass_shift"], bins=edges)
    null_counts, _ = np.histogram(nulls["reference_mass_shift"], bins=edges)
    centres = edges[:-1] + SHIFT_BIN_DA / 2

    fig, axes = create_figure(figsize=("0.5", "0.25"))
    ax = axes.next()
    ax.vlines(centres, 0, counts, color=OBSERVED_COLOR, linewidth=LINE_LARGE)
    ax.vlines(centres, 0, -null_counts, color=DECOY_COLOR, linewidth=LINE_LARGE)
    ax.axhline(0, color=TEXT_COLOR, linewidth=LINE_MEDIUM)

    named = (
        hits.loc[hits["reference_modification"].astype(bool)]
        .groupby("reference_modification")
        .agg(count=("peptide", "size"), shift=("reference_mass_shift", "median"))
    )
    labels = [
        (float(row["shift"]), f"{name}\nn = {int(row['count'])}", TEXT_COLOR)
        for name, row in named.loc[named["count"] >= ANNOTATION_MIN_COUNT].iterrows()
    ]
    # The largest pile-up after deamidation carries no modification call, and saying why is the
    # point: +57.021 Da is exactly a glycine, and every one of these is G->N or A->Q, which
    # carbamidomethylation cannot explain because it is not sanctioned on either residue.
    merge = hits.loc[(hits["reference_mass_shift"] - GLYCINE_DA).abs() < 0.01]
    if len(merge) >= ANNOTATION_MIN_COUNT:
        labels.append((GLYCINE_DA, f"G\u2192N, A\u2192Q\nno modification fits\nn = {len(merge)}", DECOY_COLOR))
    labels.sort()

    top = int(counts.max())
    ax.set_xlim(-SHIFT_WINDOW_DA, SHIFT_WINDOW_DA)
    ax.set_ylim(-max(int(null_counts.max()), 1) * 4.0, top * 1.95)
    # Callouts are placed against the axes rather than the count scale: the band above the tallest
    # bar has to hold a fixed stack of 5 pt lines, and a fraction of the counts is not that band.
    band = blended_transform_factory(ax.transData, ax.transAxes)
    callouts = [
        ax.annotate(
            text,
            xy=(shift, min(int(counts[np.searchsorted(edges, shift) - 1]) + top * 0.03, top)),
            xycoords=ax.transData,
            xytext=(shift, CALLOUT_LEVELS[rank % len(CALLOUT_LEVELS)]),
            textcoords=band,
            fontsize=FONT_SMALL,
            color=colour,
            ha="right" if shift > SHIFT_WINDOW_DA * CALLOUT_EDGE_FRACTION else "center",
            va="top",
            arrowprops={
                "arrowstyle": "-",
                "linewidth": LINE_SMALL,
                "color": colour,
                "shrinkA": 0.5,
                "shrinkB": 0.5,
            },
        )
        for rank, (shift, text, colour) in enumerate(labels)
    ]
    ax.set_xlabel("Mass shift of the substituted residue (Da)", fontsize=X_LABEL_SIZE)
    ax.set_ylabel(f"Peptides, up of {len(hits):,}\ndown of {len(nulls):,} reversed", fontsize=Y_LABEL_SIZE)
    _style(ax)
    _finish_layout(
        fig,
        ax,
        f"{len(hits):,} of {len(observed):,} unexplained peptides are\none substitution from the reference",
        pad=0.5,
    )
    # After the layout, so the callout widths are measured against the axes they end up on.
    _reanchor_callouts(fig, ax, callouts, [shift for shift, _, _ in labels])
    save_panel(fig, out_dir, "unknown_mass_shift")


@app.command("distance-profile")
def distance_profile(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw the substitution distance to each source family beside its null."""
    observed, decoy = _load(ladder_dir)
    total = len(observed)
    distances = (1, 2, 3)
    fig, axes = create_figure(figsize=("0.58", "0.33"))
    ax = axes.next()
    width = 0.14
    slot = 0
    tallest = 0.0
    for label, column, colour in SOURCES:
        for frame, bar_color, label_color, series_label in (
            (observed, colour, TEXT_COLOR, label),
            (decoy, DECOY_COLOR, DECOY_COLOR, None),
        ):
            values = [100 * float((frame[column] == distance).mean()) for distance in distances]
            ax.bar(
                np.arange(len(distances)) + (slot - 2.5) * width,
                values,
                width=width,
                color=bar_color,
                linewidth=0,
                label=series_label,
            )
            for index, value in enumerate(values):
                ax.text(
                    index + (slot - 2.5) * width,
                    value + 0.12,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_SMALL,
                    color=label_color,
                    rotation=90,
                )
            tallest = max(tallest, *values)
            slot += 1
    ax.set_xticks(np.arange(len(distances)))
    ax.set_xticklabels([str(distance) for distance in distances], fontsize=TICK_LABEL_SIZE)
    ax.set_xlabel("Substitutions to the closest equal-length window", fontsize=X_LABEL_SIZE)
    ax.set_ylabel(f"Share of {total:,} peptides (%)", fontsize=Y_LABEL_SIZE)
    # The count labels are rotated 5 pt text, which autoscale does not see, and the pool-level
    # series reaches a quarter of the pool where the per-database ones reach a few percent.
    ax.set_ylim(0, tallest * 1.34)
    _style(ax)
    _finish_layout(
        fig,
        ax,
        "Every source at equal mismatch budget\n"
        "reference, repertoires, nearest of any; each beside its reversed null (magenta)",
        pad=0.5,
    )
    save_panel(fig, out_dir, "unknown_distance_profile")


@app.command("composition")
def composition(
    origins: Annotated[Path, typer.Option(help="peptide_origins.tsv from personal_origins.")],
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw the residue composition of the unexplained pool against the reference-matching pool."""
    table = pd.read_csv(origins, sep="\t")
    shares = {}
    for origin in ("unassigned", "CDS"):
        joined = "".join(table.loc[table["origin"] == origin, "peptide"])
        shares[origin] = pd.Series(list(joined)).value_counts(normalize=True) * 100
    frame = pd.DataFrame(shares).fillna(0.0)
    frame["difference"] = frame["unassigned"] - frame["CDS"]
    frame = frame.sort_values("difference")
    unassigned = int((table["origin"] == "unassigned").sum())
    canonical = int((table["origin"] == "CDS").sum())

    fig, axes = create_figure(figsize=("0.5", "0.25"))
    ax = axes.next()
    positions = np.arange(len(frame))
    colours = [DECOY_COLOR if value < 0 else OBSERVED_COLOR for value in frame["difference"]]
    ax.bar(positions, frame["difference"].to_numpy(), width=0.74, color=colours, linewidth=0)
    ax.axhline(0, color=TEXT_COLOR, linewidth=LINE_MEDIUM)
    ax.set_xticks(positions)
    ax.set_xticklabels(frame.index, fontsize=TICK_LABEL_SIZE)
    ax.set_ylabel("Composition difference\n(percentage points)", fontsize=Y_LABEL_SIZE)
    ax.set_xlabel(
        f"Residue, I/L collapsed; {unassigned:,} unexplained vs {canonical:,} reference peptides",
        fontsize=X_LABEL_SIZE,
    )
    _style(ax)
    _finish_layout(fig, ax, "The unexplained pool is depleted in I/L", pad=0.5)
    save_panel(fig, out_dir, "unknown_composition")


@app.command("source-reach")
def source_reach(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw how far each database reaches into the pool, beside its own coincidence rate."""
    observed, decoy = _load(ladder_dir)
    total = len(observed)
    rows = []
    for column, label, floor in SOURCE_LABELS:
        hit = observed[f"{column}_mismatches"].between(floor, MAX_MISMATCH)
        null = decoy[f"{column}_mismatches"].between(floor, MAX_MISMATCH)
        rows.append(
            (label, 100 * float(hit.mean()), 100 * float(null.mean()), int(hit.sum()) / max(int(null.sum()), 1))
        )
    frame = pd.DataFrame(rows, columns=["label", "observed", "decoy", "enrichment"]).sort_values("observed")

    fig, axes = create_figure(figsize=("0.5", "0.33"))
    ax = axes.next()
    positions = np.arange(len(frame))
    height = 0.36
    ax.barh(positions + height / 2, frame["observed"], height=height, color=OBSERVED_COLOR, linewidth=0)
    ax.barh(positions - height / 2, frame["decoy"], height=height, color=DECOY_COLOR, linewidth=0)
    trailing = _keep_out_of_layout(
        [
            ax.text(
                row.observed + 1.0,
                position,
                f"{row.observed:.1f}%  vs {row.decoy:.1f}%   {row.enrichment:.0f}\u00d7",
                va="center",
                ha="left",
                fontsize=FONT_SMALL,
                color=TEXT_COLOR,
            )
            for position, row in zip(positions, frame.itertuples(), strict=True)
        ]
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(frame["label"], fontsize=TICK_LABEL_SIZE)
    ax.set_xlim(0, float(frame["observed"].max()))
    ax.set_xlabel(f"Share of {total:,} peptides within three substitutions (%)", fontsize=X_LABEL_SIZE)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    # Layout first, then fit: the layout places the axes from the tick labels' extents, and fitting
    # afterwards only grows the x limit, which moves the trailing labels inward without moving the
    # axes. Fitting first makes the layout reserve against a stale extent and the widest y label
    # lands off the canvas.
    _finish_layout(fig, ax, "Reach of every database searched,\nobserved (grey) over reversed null (magenta)", pad=1.4)
    _fit_trailing_labels(fig, ax, trailing)
    save_panel(fig, out_dir, "unknown_source_reach")


@dataclass(frozen=True)
class ProteinCensus:
    """The proteins the near misses misread, over the pool that names one."""

    counts: pd.Series
    named_total: int
    protein_total: int


def load_protein_census(ladder_dir: Path = LADDER_DIR) -> ProteinCensus:
    """Count the peptides within :data:`MAX_MISMATCH` substitutions by the gene they misread.

    Parameters
    ----------
    ladder_dir : pathlib.Path
        Directory written by ``unknown_pool ladder``.

    Returns
    -------
    ProteinCensus
        The :data:`CENSUS_TOP` most misread genes ascending, the near misses that name a protein
        and the distinct proteins they misread.
    """
    observed, _ = _load(ladder_dir)
    near = observed.loc[observed["distance"].between(1, MAX_MISMATCH)]
    entries = _anchor_entry(near)
    # A run seeded by a capped window carries no entry and can name no protein, so it leaves the
    # census and its denominator together rather than counting against a protein it never named.
    named = entries[entries.astype(bool)]
    genes = _gene_symbol(named)
    return ProteinCensus(
        counts=genes.value_counts().head(CENSUS_TOP).sort_values(),
        named_total=len(named),
        protein_total=genes.nunique(),
    )


def draw_protein_census(ax: Axes, counts: pd.Series, named_total: int, protein_total: int) -> list[Text]:
    """Draw which proteins the near misses misread, over the pool that names a protein.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Rows run bottom up, so ``counts`` arrives ascending.
    counts : pandas.Series
        Peptides misreading each gene symbol, cut to :data:`CENSUS_TOP` and sorted ascending.
    named_total : int
        Near misses that name a protein, the denominator the x label states.
    protein_total : int
        Distinct proteins the near misses misread, named by the header.

    Returns
    -------
    list of matplotlib.text.Text
        The trailing count labels, for the x axis to be fitted around once the figure is laid out.
    """
    positions = np.arange(len(counts))
    ax.barh(positions, counts.to_numpy(), height=0.74, color=CANONICAL_COLOR, linewidth=0)
    # The count alone, not the count and its share: the share is this count over the denominator
    # the axis label already states, and at 5 pt a parenthesised percentage on every row is a
    # second label column a 60.4 mm cell has no width for.
    trailing = _keep_out_of_layout(
        [
            ax.text(
                value * LADDER_LABEL_GAP,
                position,
                f"{value:,}",
                va="center",
                ha="left",
                fontsize=FONT_SMALL,
                color=TEXT_COLOR,
            )
            for position, value in zip(positions, counts.to_numpy(), strict=True)
        ]
    )
    ax.set_yticks(positions, counts.index.tolist(), fontsize=TICK_LABEL_SIZE)
    ax.set_ylim(-0.7, len(counts) - 0.3)
    # Log, because albumin holds 2,059 of these peptides and the twelfth row 180: on a linear axis
    # bounded by albumin every row below the third is a stub, which is what the tall cell drew.
    # Decade ticks and a printed count per bar, so the absolute magnitude the scale gives up is
    # still on the row that lost it.
    ax.set_xscale("log")
    ax.set_xlim(LADDER_FLOOR, float(counts.max()))
    ax.xaxis.set_major_locator(FixedLocator(LADDER_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(_count_tick))
    ax.xaxis.set_minor_locator(NullLocator())
    # Two lines because this axis is short of width, not because the panel has height to spare: at
    # 5 pt the one-line form measures 163 pt, and centred under an axes that the gene-symbol column
    # insets it ends 9 pt past the right edge of the 171 pt canvas, which `save_panel` rejects.
    # "Misreading", not "of": every peptide counted here spells something the named protein does
    # not, which is the opposite of a peptide belonging to it.
    ax.set_xlabel(
        f"Peptides misreading the protein,\nof {named_total:,} named near misses (log scale)",
        fontsize=X_LABEL_SIZE,
    )
    _style(ax)
    ax.tick_params(axis="y", length=0)
    # One header line: the two-line form the tall cell carried would take a row of genes off a cell
    # that holds twelve, and the ordering it named is what the bars themselves show.
    _set_header(ax, f"Top {CENSUS_TOP} of {protein_total:,} proteins misread")
    return trailing


@app.command("protein-census")
def protein_census(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw which proteins the near misses misread, over the pool that names a protein."""
    census = load_protein_census(ladder_dir)

    fig, axes = create_figure(figsize=("0.33", "0.25"))
    ax = axes.next()
    trailing = draw_protein_census(ax, census.counts, census.named_total, census.protein_total)
    _place_header(fig, ax, pad=0.3)
    _fit_trailing_labels(fig, ax, trailing)
    save_panel(fig, out_dir, "unknown_protein_census")


@dataclass(frozen=True)
class ReassignmentNull:
    """Each reassignment the origin ring claims, beside the count its null reaches."""

    counts: pd.Series
    nulls: pd.Series
    total: int


def load_reassignment_null(ladder_dir: Path = LADDER_DIR) -> ReassignmentNull:
    """Count the reassignment classes on the pool and on its pseudo-reversed null.

    Parameters
    ----------
    ladder_dir : pathlib.Path
        Directory written by ``unknown_pool ladder``.

    Returns
    -------
    ReassignmentNull
        Observed and null count per :data:`REASSIGNMENT_CLASSES` entry, and the pool the claims
        are drawn out of.
    """
    observed, decoy = _load(ladder_dir)
    return ReassignmentNull(counts=reassignment_counts(observed), nulls=reassignment_counts(decoy), total=len(observed))


def draw_claim_marks(ax: Axes, counts: pd.Series, nulls: pd.Series) -> list[Text]:
    """Draw each claimed reassignment as a bar with its null marked across it.

    The null is a mark, not a second bar. ``misread-family`` sits in the same figure and spends
    ``CHANCE_COLOR`` on invented residues, so a magenta null bar here would put two meanings on one
    hue inside one figure, and at 27.45 mm a paired bar leaves no band for the count under it. The
    mark is drawn in the text colour, which is chrome in every other panel of the series and so
    cannot be read as a class of its own.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Rows run top down in :data:`CLAIMED_CLASSES` order.
    counts : pandas.Series
        Observed peptide count per :data:`REASSIGNMENT_CLASSES` entry.
    nulls : pandas.Series
        The same counts measured on the pseudo-reversed pool.

    Returns
    -------
    list of matplotlib.text.Text
        The trailing count-and-enrichment labels, for the axis to be fitted around.
    """
    positions = np.arange(len(CLAIMED_CLASSES))[::-1]
    trailing: list[Text] = []
    for index, (position, name, color) in enumerate(zip(positions, CLAIMED_CLASSES, CLAIM_COLORS, strict=True)):
        value = int(counts[name])
        null = int(nulls[name])
        # A null of zero has no place on a log axis and no finite ratio, so the mark and the
        # enrichment beside it both read the floor the bars are clipped at.
        marked = max(float(null), LADDER_FLOOR)
        ax.barh(position, value, height=CLAIM_BAR_HEIGHT, color=color, linewidth=0)
        ax.vlines(
            marked,
            position - CLAIM_MARK_HALF,
            position + CLAIM_MARK_HALF,
            color=TEXT_COLOR,
            linewidth=LINE_LARGE,
        )
        trailing.append(
            ax.text(
                value * LADDER_LABEL_GAP,
                position,
                f"{value:,}   {value / marked:.0f}\u00d7",
                va="center",
                ha="left",
                fontsize=FONT_SMALL,
                color=TEXT_COLOR,
            )
        )
        # The null names itself once. A second caption carrying "pseudo-reversed" spends a third of
        # this cell's width on a term the reader met in the row above.
        ax.annotate(
            f"{null:,} in the pseudo-reversed null" if index == 0 else f"{null:,}",
            xy=(marked, position - CLAIM_MARK_HALF),
            xytext=(0.0, -CLAIM_CAPTION_PAD_PT),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=FONT_SMALL,
            color=TEXT_COLOR,
        )
    ax.set_yticks(positions, list(CLAIM_LABELS), fontsize=TICK_LABEL_SIZE)
    ax.set_ylim(-(CLAIM_MARK_HALF + CLAIM_CAPTION_BAND), float(positions.max()) + CLAIM_MARK_HALF)
    return _keep_out_of_layout(trailing)


def draw_reassignment_null(ax: Axes, counts: pd.Series, nulls: pd.Series, total: int) -> list[Text]:
    """Draw each reassignment the origin ring claims beside the count its null reaches.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Rows run top down in :data:`CLAIMED_CLASSES` order.
    counts : pandas.Series
        Observed peptide count per :data:`REASSIGNMENT_CLASSES` entry.
    nulls : pandas.Series
        The same counts measured on the pseudo-reversed pool.
    total : int
        Unexplained peptides the claims are drawn out of, named by the x label.

    Returns
    -------
    list of matplotlib.text.Text
        The trailing count-and-enrichment labels, for the x axis to be fitted around once the
        figure is laid out.
    """
    trailing = draw_claim_marks(ax, counts, nulls)
    ax.set_xscale("log")
    ax.set_xlim(LADDER_FLOOR, float(counts[list(CLAIMED_CLASSES)].max()))
    ax.xaxis.set_major_locator(FixedLocator(LADDER_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(_count_tick))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(f"Peptides of {total:,}, log scale", fontsize=X_LABEL_SIZE)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    # No legend and no second header line: the mark carries its own name in the row it marks, which
    # is the only key a 27.45 mm cell can hold without spending a bar on it.
    _set_header(ax, "Reassignment claims against their null")
    return trailing


@app.command("reassignment-null")
def reassignment_null(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw each reassignment the origin ring claims beside the count its null reaches."""
    claims = load_reassignment_null(ladder_dir)
    claimed = list(CLAIMED_CLASSES)

    fig, axes = create_figure(figsize=("0.33", "0.15"))
    ax = axes.next()
    trailing = draw_reassignment_null(ax, claims.counts, claims.nulls, claims.total)
    _place_header(fig, ax, pad=0.3)
    _fit_trailing_labels(fig, ax, trailing)
    for name in claimed:
        logger.info(
            "{}: {:,} observed, {:,} in the pseudo-reversed null, {:.1f}x",
            name,
            int(claims.counts[name]),
            int(claims.nulls[name]),
            int(claims.counts[name]) / max(int(claims.nulls[name]), 1),
        )
    logger.info(
        "Claimed in total: {:,} observed, {:,} null, {:.1f}x, out of {:,} unexplained peptides",
        int(claims.counts[claimed].sum()),
        int(claims.nulls[claimed].sum()),
        int(claims.counts[claimed].sum()) / max(int(claims.nulls[claimed].sum()), 1),
        claims.total,
    )
    save_panel(fig, out_dir, "unknown_reassignment_null")


@app.command("public-evidence")
def public_evidence(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw how many of the peptides anyone else has ever observed."""
    observed, decoy = _load(ladder_dir)
    total = len(observed)
    labels = ("exact", "1 sub.", "2 sub.", "3 sub.", "no match")
    counts = [int((observed["observed_plasma_mismatches"] == step).sum()) for step in (0, 1, 2, 3)]
    nulls = [int((decoy["observed_plasma_mismatches"] == step).sum()) for step in (0, 1, 2, 3)]
    counts.append(total - sum(counts))
    nulls.append(total - sum(nulls))

    fig, axes = create_figure(figsize=("0.4", "0.25"))
    ax = axes.next()
    positions = np.arange(len(labels))
    width = 0.38
    ax.bar(positions - width / 2, counts, width=width, color=OBSERVED_COLOR, linewidth=0)
    ax.bar(positions + width / 2, nulls, width=width, color=DECOY_COLOR, linewidth=0)
    for position, value, null in zip(positions, counts, nulls, strict=True):
        rows = ((-width / 2, value, TEXT_COLOR), (width / 2, null, DECOY_COLOR))
        for offset, count, color in rows:
            ax.text(
                position + offset,
                count + total * 0.012,
                f"{count:,}",
                ha="center",
                va="bottom",
                fontsize=FONT_SMALL,
                color=color,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=TICK_LABEL_SIZE)
    ax.set_ylim(0, total * 1.12)
    ax.set_xlabel("Distance to the closest peptide PeptideAtlas has seen in plasma", fontsize=X_LABEL_SIZE)
    ax.set_ylabel(f"Peptides of {total:,}", fontsize=Y_LABEL_SIZE)
    _style(ax)
    _finish_layout(
        fig,
        ax,
        f"{counts[0]:,} of {total:,} ({100 * counts[0] / total:.2f}%) have ever been observed;\n"
        f"{counts[1]:,} are one substitution from one that has",
        pad=0.4,
    )
    save_panel(fig, out_dir, "unknown_public_evidence")


def _terminal_anchors(peptides: list[str], text: ProteinText) -> pd.DataFrame:
    """Return the reference-present terminal anchors shared by several pool peptides.

    An anchor is a peptide's first or last :data:`ANCHOR_LENGTH` residues, kept only when the
    reference proteome actually contains that string. A pool peptide carrying such an anchor read
    part of a real protein correctly, so counting the peptides per anchor counts how many distinct
    wrong answers one region of one protein produced.
    """
    members: dict[tuple[str, str], list[str]] = {}
    for peptide in peptides:
        if len(peptide) < ANCHOR_LENGTH + 2:
            continue
        for side, anchor in (("N", peptide[:ANCHOR_LENGTH]), ("C", peptide[-ANCHOR_LENGTH:])):
            members.setdefault((side, anchor), []).append(peptide)
    rows = []
    for (side, anchor), group in members.items():
        if len(group) < ANCHOR_MIN_MEMBERS:
            continue
        hit = nearest(text, anchor, max_mismatch=0)
        if hit is None:
            continue
        gene = re.search(r"GN=(\S+)", hit.entry)
        rows.append(
            {
                "side": side,
                "anchor": anchor,
                "members": len(group),
                "gene": gene.group(1) if gene else hit.entry.split("|")[-1].split()[0],
                "peptides": sorted(group, key=len),
            }
        )
    return pd.DataFrame(rows).sort_values("members", ascending=False).reset_index(drop=True)


def load_anchor_families(
    ladder_dir: Path = LADDER_DIR, reference_fasta: Path = DEFAULT_REFERENCE_FASTA
) -> pd.DataFrame:
    """Rank the terminal-anchor families the pool shares, deepest last.

    Parameters
    ----------
    ladder_dir : pathlib.Path
        Directory written by ``unknown_pool ladder``.
    reference_fasta : pathlib.Path
        Canonical reference proteome an anchor has to be present in to count.

    Returns
    -------
    pandas.DataFrame
        The :data:`FAMILY_TOP` largest families as ``_terminal_anchors`` returns them, ascending by
        ``members`` so the rows draw bottom up.
    """
    observed, _ = _load(ladder_dir)
    text = build_protein_text(read_fasta(reference_fasta))
    return _terminal_anchors(observed["peptide"].tolist(), text).head(FAMILY_TOP).sort_values("members")


def draw_anchor_families(ax: Axes, families: pd.DataFrame) -> None:
    """Draw how many distinct unexplained peptides each correctly-read protein region produced.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. Rows run bottom up, so ``families`` arrives ascending by ``members``.
    families : pandas.DataFrame
        Terminal-anchor families as ``_terminal_anchors`` returns them, sorted ascending.
    """
    positions = np.arange(len(families))
    ax.barh(positions, families["members"].to_numpy(), height=0.74, color=OBSERVED_COLOR, linewidth=0)
    for position, row in zip(positions, families.itertuples(), strict=True):
        ax.text(
            row.members + families["members"].max() * 0.02,
            position,
            f"{row.members}",
            va="center",
            ha="left",
            fontsize=FONT_SMALL,
            color=TEXT_COLOR,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(
        [f"{row.anchor} {row.side}-term  {row.gene}" for row in families.itertuples()], fontsize=TICK_LABEL_SIZE
    )
    ax.set_xlim(0, families["members"].max() * 1.34)
    ax.set_xlabel("Unexplained peptides", fontsize=X_LABEL_SIZE)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    _set_header(ax, "One correctly-read protein region,\nmany different wrong completions")


@app.command("anchor-families")
def anchor_families(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    reference_fasta: Annotated[Path, typer.Option(help="Canonical reference proteome.")] = DEFAULT_REFERENCE_FASTA,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw how many distinct unexplained peptides each correctly-read protein region produced."""
    families = load_anchor_families(ladder_dir, reference_fasta)

    fig, axes = create_figure(figsize=("0.5", "0.33"))
    ax = axes.next()
    draw_anchor_families(ax, families)
    _place_header(fig, ax, pad=0.4)
    save_panel(fig, out_dir, "unknown_anchor_families")


@dataclass(frozen=True)
class MisreadFamily:
    """One anchor family, the members drawn for it and the tables they are drawn against."""

    family: pd.Series
    peptides: list[str]
    evidence: pd.DataFrame
    text: ProteinText


def load_misread_family(
    ladder_dir: Path = LADDER_DIR,
    reference_fasta: Path = DEFAULT_REFERENCE_FASTA,
    anchor: str = "",
    members: int = FAMILY_MEMBERS,
) -> MisreadFamily:
    """Pick one anchor family and the members drawn for it, best-attested first.

    Parameters
    ----------
    ladder_dir : pathlib.Path
        Directory written by ``unknown_pool ladder``.
    reference_fasta : pathlib.Path
        Canonical reference proteome, read both for the anchors and for the runs the rows shade.
    anchor : str
        Anchor to draw; the largest family when empty.
    members : int
        Family members to keep, taken by donor count and then alphabetically.

    Returns
    -------
    MisreadFamily
        The chosen family, its members in row order, the ladder table indexed by peptide and the
        reference text the rows are shaded against.
    """
    observed, _ = _load(ladder_dir)
    text = build_protein_text(read_fasta(reference_fasta))
    families = _terminal_anchors(observed["peptide"].tolist(), text)
    family = families.loc[families["anchor"] == anchor].iloc[0] if anchor else families.iloc[0]
    evidence = observed.set_index("peptide")
    ranked = sorted(family["peptides"], key=lambda peptide: (-int(evidence.loc[peptide, "donors"]), peptide))
    return MisreadFamily(family=family, peptides=ranked[:members], evidence=evidence, text=text)


def draw_misread_family(
    ax: Axes, family: pd.Series, peptides: Sequence[str], evidence: pd.DataFrame, text: ProteinText
) -> None:
    """Draw one family residue by residue, shading what one protein spells exactly.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on. One row per peptide, top down in the order given, and no axis furniture:
        the grid carries its own residue labels.
    family : pandas.Series
        The family being drawn, read for its anchor, terminus, gene and member count.
    peptides : Sequence of str
        Family members, in row order.
    evidence : pandas.DataFrame
        Ladder table indexed by peptide, read for the donor and PSM counts beside each row.
    text : alphanovo.utils.near_match.ProteinText
        Reference proteome the exactly-spelled runs are found in.
    """
    width = max(len(peptide) for peptide in peptides)
    for row, peptide in enumerate(peptides):
        covered = set()
        for start, length, _ in anchor_coverage(text, peptide, min_run=FAMILY_RUN_MIN).runs:
            covered.update(range(start, start + length))
        # Align on the shared terminus so the anchor forms a visible column.
        shift = width - len(peptide) if family["side"] == "C" else 0
        for column, residue in enumerate(peptide):
            face, wash, ink = (CANONICAL_COLOR, 1.0, "white") if column in covered else (DECOY_COLOR, 0.55, TEXT_COLOR)
            ax.add_patch(
                Rectangle(
                    (column + shift, -row),
                    1,
                    1,
                    facecolor=face,
                    alpha=wash,
                    edgecolor="white",
                    linewidth=LINE_SMALL,
                )
            )
            ax.text(
                column + shift + 0.5,
                -row + 0.5,
                residue,
                ha="center",
                va="center",
                fontsize=FONT_SMALL,
                color=ink,
            )
        ax.text(
            width + 0.6,
            -row + 0.5,
            f"{int(evidence.loc[peptide, 'donors'])} donors, {int(evidence.loc[peptide, 'psms'])} PSMs",
            ha="left",
            va="center",
            fontsize=FONT_SMALL,
            color=TEXT_COLOR,
        )
    # The reserve to the right of the grid holds the donor and PSM count and nothing else, so it is
    # sized to that string rather than rounded up: 9.5 columns left 5.5 mm of the canvas unused.
    ax.set_xlim(-0.4, width + 8.7)
    ax.set_ylim(-len(peptides) + 0.6, 1.4)
    ax.axis("off")
    _set_header(
        ax,
        f"{family['members']} unassigned peptides share the {family['anchor']} anchor of {family['gene']};\n"
        "grey is spelled exactly by that protein, magenta residues are invented",
    )


@app.command("misread-family")
def misread_family(
    ladder_dir: Annotated[Path, typer.Option(help="Directory written by unknown_pool ladder.")] = LADDER_DIR,
    reference_fasta: Annotated[Path, typer.Option(help="Canonical reference proteome.")] = DEFAULT_REFERENCE_FASTA,
    anchor: Annotated[str, typer.Option(help="Anchor to draw; defaults to the largest family.")] = "",
    members: Annotated[int, typer.Option(help="Family members to draw.")] = FAMILY_MEMBERS,
    out_dir: Annotated[Path, typer.Option(help="Panel destination.")] = DEFAULT_OUT_DIR,
) -> None:
    """Draw one family residue by residue, shading what one protein spells exactly."""
    chosen = load_misread_family(ladder_dir, reference_fasta, anchor, members)

    # 0.25 height (45.75 mm): same row height as the rest of the main figure; see explanation-ladder.
    fig, axes = create_figure(figsize=("0.5", "0.25"))
    ax = axes.next()
    draw_misread_family(ax, chosen.family, chosen.peptides, chosen.evidence, chosen.text)
    _place_header(fig, ax, pad=0.4)
    save_panel(fig, out_dir, "unknown_misread_family")


if __name__ == "__main__":
    app()
