"""Render the three IG-antibody panels for the 18-donor plasma holdout cohort.

Each Typer command emits one unlettered ``.pdf``, ``.png``, and self-contained
``.html`` panel into ``runs/plasma/panels``:

``ig-origin-shares``
    Where the explained peptides come from, sized so that the IG repertoire's
    majority share of them is the immediate read.
``ig-donor-concordance``
    The headline control: singly-detected private IG peptides are found in the
    donor whose repertoire carries them far more often than chance allows.
``ig-donor-spread``
    How many donors' repertoires carry each IG peptide, separating shared
    germline framework from the private n = 1 tail.

Inputs are the summary tables written by the personal-origins assignment; the
panels never recompute peptide assignment, so on-figure numbers are exactly the
numbers in those tables.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.stats import binomtest

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.figure import PANEL_TITLE_PAD_PT, create_figure, pin_panel_axes, set_panel_title
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CHANCE_COLOR,
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    UNCONFIRMED_COLOR,
    VARIANT_COLOR,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.plasma_literature_panels import (
    ORIGIN_COLORS,
    ORIGIN_STRATA,
    ORIGIN_STRATUM_BY_SOURCE,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT, load_private_ig
from experiments.plasma.panels.plasma_sample_panels import load_prep_replication
from experiments.plasma.plasma_config import DONORS, N_DONORS, PERSONAL_ORIGINS_DIRECTORY

mpl.use("Agg")

app = typer.Typer(add_completion=False)
DONOR_TICK_LABELS = tuple(donor.removeprefix("Ind") for donor in DONORS)


FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_LARGE = plot_settings.linewidths["large"]


# Explained strata of cohort_division.tsv, in left-to-right bar order. The unassigned
# stratum is deliberately absent: this panel divides only what an origin explains.
EXPLAINED_STRATA: list[tuple[str, list[str], str]] = [
    ("Canonical CDS", ["human canonical (SwissProt reference)"], CANONICAL_COLOR),
    ("Variant", ["human variant - public", "human variant - private"], VARIANT_COLOR),
    ("IG public", ["IG public"], IG_PUBLIC_COLOR),
    ("IG private", ["IG private"], IG_PRIVATE_COLOR),
]
IG_LABELS = ("IG public", "IG private")
IG_BY_DONOR_TITLE = "IG peptides per donor"
IG_DONOR_SPREAD_TITLE = "IG sharing across donors"
PRIVATE_PAIR_COUNTS_TITLE = "Private pairs by repertoire donor"
PRIVATE_PAIR_FRACTIONS_TITLE = "Owner detection of private pairs"
PRIVATE_PAIR_CLASSES = ("owner_only", "owner_and_others", "other_only")
PRIVATE_PAIR_LABELS = {
    "owner_only": "owner only",
    "owner_and_others": "owner + others",
    "other_only": "other donors only",
}
PRIVATE_PAIR_COLORS = {
    "owner_only": IG_PRIVATE_COLOR,
    "owner_and_others": IG_PUBLIC_COLOR,
    "other_only": UNCONFIRMED_COLOR,
}


def _despine(ax: Axes, *, left: bool = False) -> None:
    """Hide the top/right spines (and the left one when ``left`` is set)."""
    for side in ("top", "right", *(("left",) if left else ())):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_linewidth(LINE_MEDIUM)


@dataclass(frozen=True)
class ExplainedSplit:
    """The explained-peptide split, one entry per bar segment."""

    segments: tuple[tuple[str, int, str], ...]

    @property
    def total(self) -> int:
        """Total explained peptides."""
        return sum(count for _, count, _ in self.segments)

    @property
    def ig(self) -> int:
        """Peptides explained by an IG repertoire (public + private)."""
        return sum(count for label, count, _ in self.segments if label in IG_LABELS)


def load_explained_split(data_root: Path) -> ExplainedSplit:
    """Collapse ``cohort_division.tsv`` into the explained-origin segments.

    Parameters
    ----------
    data_root
        Cohort figure-data directory holding ``cohort_division.tsv``.

    Returns
    -------
    ExplainedSplit
        Segment labels, peptide counts and colors in bar order.
    """
    division = pd.read_csv(data_root / "cohort_division.tsv", sep="\t").set_index("stratum")["peptides"]
    segments = []
    for label, strata, color in EXPLAINED_STRATA:
        missing = [stratum for stratum in strata if stratum not in division.index]
        if missing:
            raise ValueError(f"cohort_division.tsv is missing strata {missing}")
        segments.append((label, int(division[strata].sum()), color))
    return ExplainedSplit(segments=tuple(segments))


def draw_origin_shares(ax: Axes, split: ExplainedSplit) -> None:
    """Draw the explained-origin stacked bar with the IG majority bracketed.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    split : ExplainedSplit
        Ordered explained-origin counts, labels, and colours.
    """
    left = 0.0
    tiny_cut = 0.02 * split.total  # below this a segment is sub-pixel and needs a leader
    narrow_cut = 0.12 * split.total  # above this the label fits on one line inside the bar
    ig_span: list[float] = []
    for label, n, color in split.segments:
        ax.barh(0, n, left=left, height=0.5, color=color, linewidth=0)
        center = left + n / 2
        if label in IG_LABELS:
            ig_span += [left, left + n]
        if n >= tiny_cut:
            # Narrow segments only fit their label word-stacked.
            stacked = label if n >= narrow_cut else label.replace(" ", "\n")
            ax.text(
                center,
                0,
                f"{stacked}\n{n:,}",
                ha="center",
                va="center",
                fontsize=FONT_MEDIUM,
                color="white",
                fontweight="bold",
                linespacing=1.3,
            )
        else:
            # Widthless slivers: mark the position with a tick, carry the count in text.
            ax.plot([center, center], [-0.25, 0.42], color=color, lw=LINE_LARGE, solid_capstyle="butt", zorder=3)
            ax.annotate(
                f"{label} {n:,}",
                xy=(center, 0.42),
                xytext=(center, 0.70),
                ha="center",
                va="bottom",
                fontsize=FONT_SMALL,
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": LINE_MEDIUM, "shrinkA": 0, "shrinkB": 0},
            )
        left += n

    # Bracket the two IG segments: the panel exists to make this share obvious.
    x0, x1 = min(ig_span), max(ig_span)
    y = -0.42
    ax.plot([x0, x1], [y, y], color=IG_PRIVATE_COLOR, lw=LINE_LARGE, solid_capstyle="butt")
    for x in (x0, x1):
        ax.plot([x, x], [y, y + 0.07], color=IG_PRIVATE_COLOR, lw=LINE_LARGE, solid_capstyle="butt")
    share = 100 * split.ig / split.total
    ax.text(
        (x0 + x1) / 2,
        y - 0.08,
        f"IG antibody repertoire: {split.ig:,} / {split.total:,} explained ({share:.1f}%)",
        ha="center",
        va="top",
        fontsize=TITLE_SIZE,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
    )

    ax.set_xlim(0, split.total)
    # Keep tiny-segment labels inside the axes.
    ax.set_ylim(-0.80, 0.83)
    ax.set_yticks([])
    ax.set_xlabel("Peptides at 1% DIA-NN FDR", fontsize=X_LABEL_SIZE)
    ax.xaxis.set_major_locator(MultipleLocator(2000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0"))
    ax.tick_params(axis="x", length=2.5, width=LINE_MEDIUM, pad=1.5, labelsize=TICK_LABEL_SIZE)
    _despine(ax, left=True)


@app.command("ig-origin-shares")
def ig_origin_shares(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the explained-origin share panel.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory.
    out_dir : Path
        Panel output directory.
    """
    split = load_explained_split(data_root)
    fig, axm = create_figure(figsize=("single", "0.2"))
    ax = axm.next()
    draw_origin_shares(ax, split)
    save_panel(fig, out_dir, "ig_origin_shares")
    logger.info("Explained {:,} peptides; IG {:,} ({:.2f}%)", split.total, split.ig, 100 * split.ig / split.total)


def load_dia_confirmed_origins(data_root: Path) -> pd.Series:
    """Count every DIA-confirmed peptide by the origin stratum that explains it.

    Reads the origin assignment directly rather than recomputing it, so the panel's numbers are
    exactly the assignment's numbers. The stratum vocabulary is
    :data:`plasma_literature_panels.ORIGIN_STRATA`, shared so this panel and the rarefaction and
    prep-complementarity panels cannot drift into two namings of the same five categories.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.

    Returns
    -------
    pandas.Series
        Peptide count per origin stratum, indexed in :data:`ORIGIN_STRATA` order.
    """
    path = data_root / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv"
    table = pd.read_csv(path, sep="\t", usecols=["origin", "sharing"])
    pairs = list(zip(table["origin"], table["sharing"], strict=True))
    unexpected = set(pairs) - set(ORIGIN_STRATUM_BY_SOURCE)
    if unexpected:
        raise ValueError(f"{path} carries unmapped (origin, sharing) pairs: {sorted(unexpected)}")
    strata = [ORIGIN_STRATUM_BY_SOURCE[pair] for pair in pairs]
    counts = pd.Series(strata).value_counts().reindex(ORIGIN_STRATA).fillna(0).astype(int)
    assert int(counts.sum()) == len(table), "every peptide must land in exactly one origin stratum"
    assert (counts > 0).all(), "an empty origin stratum means the assignment changed shape"
    return counts


def draw_dia_confirmed_origins(ax: Axes, counts: pd.Series) -> None:
    """Draw the origin breakdown as horizontal bars, largest stratum at the top."""
    ordered = counts.sort_values()
    total = int(counts.sum())
    y = np.arange(len(ordered))
    ax.barh(y, ordered.to_numpy(), color=[ORIGIN_COLORS[name] for name in ordered.index], linewidth=0)
    for index, value in enumerate(ordered):
        ax.text(
            value + total * 0.012,
            index,
            f"{value:,} ({100 * value / total:.1f}%)",
            va="center",
            ha="left",
            fontsize=FONT_SMALL,
            color=TEXT_COLOR,
        )
    ax.set_yticks(y, list(ordered.index))
    # Headroom for the count labels, which sit outside the bar so a hairline stratum
    # (CDS variant, 20 of 48,995) is still readable.
    ax.set_xlim(0, float(ordered.max()) * 1.42)
    ax.set_xlabel("DIA-confirmed peptides", fontsize=X_LABEL_SIZE)
    set_panel_title(ax.get_figure(), ax, f"Origin of every DIA-confirmed peptide (n = {total:,})", fontsize=TITLE_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


@app.command("dia-confirmed-origins")
def dia_confirmed_origins(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render where every DIA-confirmed peptide comes from, as one bar per origin stratum.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Panel output directory.
    """
    counts = load_dia_confirmed_origins(data_root)
    fig, axm = create_figure(figsize=("0.58", "0.25"))
    draw_dia_confirmed_origins(axm.next(), counts)
    save_panel(fig, out_dir, "plasma_dia_confirmed_origins")
    logger.info(
        "DIA-confirmed origins ({:,} peptides): {}",
        int(counts.sum()),
        "; ".join(f"{name} {value:,} ({100 * value / counts.sum():.1f}%)" for name, value in counts.items()),
    )


def load_ig_by_donor(data_root: Path) -> pd.DataFrame:
    """Per-donor count of DIA-confirmed IG peptides that donor's repertoire carries.

    The private column counts peptides carried by that donor alone, so it sums to the cohort's
    private total. The public column counts peptides that donor shares with at least one other,
    so it sums to (peptide, donor) incidences rather than to the distinct public total -- a
    public peptide is deliberately counted once per donor carrying it, because the question here
    is what each donor's own repertoire holds.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.

    Returns
    -------
    pandas.DataFrame
        Indexed by donor, columns ``private`` and ``public``.
    """
    path = data_root / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv"
    table = pd.read_csv(path, sep="\t", usecols=["origin", "sharing", "origin_donors"])
    ig = table[table["origin"] == "IG"]
    if ig.empty:
        raise ValueError(f"{path} carries no IG-origin peptides")
    exploded = ig.assign(donor=ig["origin_donors"].str.split(";")).explode("donor")
    counts = pd.crosstab(exploded["donor"], exploded["sharing"])
    counts = counts.reindex(index=list(DONORS), columns=["private", "public"], fill_value=0).astype(int)
    assert int(counts["private"].sum()) == int((ig["sharing"] == "private").sum()), (
        "a private peptide belongs to exactly one donor, so the column must sum to the private total"
    )
    assert (counts["private"] > 0).all(), "every donor must carry at least one private IG peptide"
    return counts


def _private_pair_counts(private: pd.DataFrame) -> pd.DataFrame:
    """Partition private peptide-repertoire pairs by where DIA detected the peptide."""
    required = {"origin_donors", "n_donors_detected", "owner_detected"}
    missing = required - set(private)
    if missing:
        raise ValueError(f"private IG table lacks columns: {sorted(missing)}")
    if private["origin_donors"].astype(str).str.contains(";").any():
        raise ValueError("a private peptide-repertoire pair must name exactly one repertoire donor")
    owner_detected = private["owner_detected"].astype(bool)
    single_detection = private["n_donors_detected"].eq(1)
    pair_class = np.select(
        [owner_detected & single_detection, owner_detected],
        ["owner_only", "owner_and_others"],
        default="other_only",
    )
    pairs = private.assign(pair_class=pair_class)
    counts = pd.crosstab(pairs["origin_donors"], pairs["pair_class"])
    counts = counts.reindex(index=list(DONORS), columns=list(PRIVATE_PAIR_CLASSES), fill_value=0).astype(int)
    counts["total"] = counts.loc[:, PRIVATE_PAIR_CLASSES].sum(axis=1)
    if int(counts["total"].sum()) != len(private):
        raise RuntimeError("private pair classes do not partition the input rows")
    if (counts["total"] <= 0).any():
        missing_donors = counts.index[counts["total"] <= 0].tolist()
        raise ValueError(f"private pair table has no rows for donors: {missing_donors}")
    return counts


def load_private_pair_counts(data_root: Path) -> pd.DataFrame:
    """Load and partition private peptide-repertoire pairs for every donor."""
    return _private_pair_counts(load_private_ig(data_root))


def _draw_private_pair_key(ax: Axes) -> None:
    for index, pair_class in enumerate(PRIVATE_PAIR_CLASSES):
        ax.text(
            0.98,
            0.97 - index * 0.085,
            f"■ {PRIVATE_PAIR_LABELS[pair_class]}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=FONT_SMALL,
            color=PRIVATE_PAIR_COLORS[pair_class] if pair_class != "other_only" else MUTED_TEXT_COLOR,
        )


def draw_private_pair_counts(ax: Axes, counts: pd.DataFrame) -> None:
    """Draw private peptide-repertoire pair counts for each repertoire donor."""
    x = np.arange(N_DONORS)
    bottom = np.zeros(N_DONORS, dtype=float)
    for pair_class in PRIVATE_PAIR_CLASSES:
        values = counts[pair_class].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, color=PRIVATE_PAIR_COLORS[pair_class], width=0.72, linewidth=0)
        bottom += values
    ax.set_xlim(-0.7, N_DONORS - 0.3)
    ax.set_ylim(0, float(bottom.max()) * 1.28)
    ax.set_xticks(range(0, N_DONORS, 3), [DONOR_TICK_LABELS[index] for index in range(0, N_DONORS, 3)])
    ax.set_xlabel("Repertoire donor", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Private pairs", fontsize=Y_LABEL_SIZE)
    ax.set_title(PRIVATE_PAIR_COUNTS_TITLE, loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=TITLE_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax.grid(axis="y", color=GRID_COLOR)
    ax.set_axisbelow(True)
    _draw_private_pair_key(ax)
    _despine(ax)


def draw_private_pair_fractions(ax: Axes, counts: pd.DataFrame) -> None:
    """Draw where each repertoire donor's private pairs were detected by DIA."""
    fractions = counts.loc[:, PRIVATE_PAIR_CLASSES].div(counts["total"], axis=0) * 100.0
    x = np.arange(N_DONORS)
    bottom = np.zeros(N_DONORS, dtype=float)
    for pair_class in PRIVATE_PAIR_CLASSES:
        values = fractions[pair_class].to_numpy()
        ax.bar(x, values, bottom=bottom, color=PRIVATE_PAIR_COLORS[pair_class], width=0.72, linewidth=0)
        bottom += values
    ax.set_xlim(-0.7, N_DONORS - 0.3)
    ax.set_ylim(0, 112)
    ax.set_xticks(range(0, N_DONORS, 3), [DONOR_TICK_LABELS[index] for index in range(0, N_DONORS, 3)])
    ax.set_xlabel("Repertoire donor", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Private pairs (%)", fontsize=Y_LABEL_SIZE)
    ax.set_title(PRIVATE_PAIR_FRACTIONS_TITLE, loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=TITLE_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax.grid(axis="y", color=GRID_COLOR)
    ax.set_axisbelow(True)
    _draw_private_pair_key(ax)
    _despine(ax)


def draw_ig_by_donor(ax: Axes, counts: pd.DataFrame) -> None:
    """Draw private IG per donor as bars against public IG on a twin axis.

    Public outnumbers private by roughly fifty to one per donor, so stacking or grouping the two
    on one scale would render every private bar as a hairline. The twin axis keeps both readable
    and makes the ratio itself the visible result.
    """
    x = np.arange(N_DONORS)
    ax.bar(x, counts["private"].to_numpy(), color=IG_PRIVATE_COLOR, linewidth=0, width=0.72)
    ax.set_ylim(0, float(counts["private"].max()) * 1.12)
    ax.set_ylabel("Private IG peptides", color=IG_PRIVATE_COLOR, fontsize=Y_LABEL_SIZE)
    ax.tick_params(axis="y", colors=IG_PRIVATE_COLOR, labelsize=TICK_LABEL_SIZE)
    ax.set_xticks(range(0, N_DONORS, 3), [DONOR_TICK_LABELS[index] for index in range(0, N_DONORS, 3)])
    ax.set_xlim(-0.7, N_DONORS - 0.3)
    ax.set_xlabel("Donor", fontsize=X_LABEL_SIZE)
    ax.tick_params(axis="x", labelsize=TICK_LABEL_SIZE)

    public_axis = ax.twinx()
    public_axis.plot(
        x,
        counts["public"].to_numpy(),
        color=IG_PUBLIC_COLOR,
        linewidth=LINE_MEDIUM,
        marker="o",
        markersize=1.8,
    )
    public_axis.set_ylim(0, float(counts["public"].max()) * 1.12)
    public_axis.set_ylabel("Public IG peptides", color=IG_PUBLIC_COLOR, fontsize=Y_LABEL_SIZE)
    public_axis.tick_params(axis="y", colors=IG_PUBLIC_COLOR, labelsize=TICK_LABEL_SIZE)
    public_axis.grid(visible=False)
    # An axes-level title so the composite reserves and moves it with this cell; the standalone
    # command re-places it at the figure-wide inset afterwards.
    ax.set_title(IG_BY_DONOR_TITLE, loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=TITLE_SIZE)


@app.command("private-pair-counts")
def private_pair_counts(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render private peptide-repertoire pair counts by repertoire donor."""
    counts = load_private_pair_counts(data_root)
    fig, axm = create_figure(figsize=("0.25", "0.2"))
    ax = axm.next()
    draw_private_pair_counts(ax, counts)
    set_panel_title(fig, ax, PRIVATE_PAIR_COUNTS_TITLE, fontsize=TITLE_SIZE)
    pin_panel_axes(fig, ax)
    save_panel(fig, out_dir, "plasma_private_pair_counts")
    logger.info(
        "Private pairs {:,}; owner-only {:,}; owner-and-others {:,}; other-only {:,}",
        int(counts["total"].sum()),
        int(counts["owner_only"].sum()),
        int(counts["owner_and_others"].sum()),
        int(counts["other_only"].sum()),
    )


@app.command("private-pair-fractions")
def private_pair_fractions(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the detection partition of every donor's private peptide-repertoire pairs."""
    counts = load_private_pair_counts(data_root)
    fig, axm = create_figure(figsize=("0.25", "0.2"))
    ax = axm.next()
    draw_private_pair_fractions(ax, counts)
    set_panel_title(fig, ax, PRIVATE_PAIR_FRACTIONS_TITLE, fontsize=TITLE_SIZE)
    pin_panel_axes(fig, ax)
    save_panel(fig, out_dir, "plasma_private_pair_fractions")


@app.command("ig-by-donor")
def ig_by_donor(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render per-donor private and public IG peptide counts.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Panel output directory.
    """
    counts = load_ig_by_donor(data_root)
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    ax = axm.next()
    draw_ig_by_donor(ax, counts)
    set_panel_title(fig, ax, IG_BY_DONOR_TITLE, fontsize=TITLE_SIZE)
    # Pinned to the measured panel bands so this cell's axes box holds exactly its own furniture.
    pin_panel_axes(fig, ax)
    save_panel(fig, out_dir, "plasma_ig_by_donor")
    logger.info(
        "IG per donor: private {}-{} (median {:.0f}); public {:,}-{:,}; every one of {} donors carries at least one private",
        int(counts["private"].min()),
        int(counts["private"].max()),
        counts["private"].median(),
        int(counts["public"].min()),
        int(counts["public"].max()),
        N_DONORS,
    )


@dataclass(frozen=True)
class Concordance:
    """Own-donor detection rate of singly-detected private IG peptides."""

    n_own: int
    n_total: int
    ci_low: float
    ci_high: float
    p_value: float
    replication_low: float
    replication_median: float
    replication_high: float

    @property
    def rate(self) -> float:
        """Observed own-donor fraction."""
        return self.n_own / self.n_total

    @property
    def chance(self) -> float:
        """Fraction expected if a single detection landed in a random donor."""
        return 1 / N_DONORS

    @property
    def enrichment(self) -> float:
        """Observed rate over the chance rate."""
        return self.rate / self.chance


def load_concordance(data_root: Path) -> Concordance:
    """Recompute the own-donor concordance from ``private_concordance.tsv``.

    Restricted to private IG peptides detected in exactly one donor, so under the
    null "detected in the owner" is a one-in-18 draw. The same-donor Neat/SPEC
    agreement from ``prep_replication.tsv`` travels with the rate because it sets
    the scale a perfect owner-detector could reach: one plasma preparation misses
    a quarter of the peptides its own replicate finds, so an owner-detection rate
    near 100% is not attainable even when every private peptide is donor-specific.

    Parameters
    ----------
    data_root
        Cohort figure-data directory holding ``personal_origins/``.

    Returns
    -------
    Concordance
        Counts, Clopper-Pearson 95% interval, exact binomial p-value, and the
        same-donor preparation-agreement range.
    """
    table = load_private_ig(data_root)
    single = table[table["n_donors_detected"] == 1]
    if single.empty:
        raise ValueError("private IG table has no peptides detected in exactly one donor")
    n_own = int(single["owner_detected"].sum())
    n_total = len(single)
    test = binomtest(n_own, n_total, 1 / N_DONORS)
    ci = test.proportion_ci(confidence_level=0.95)
    jaccard = load_prep_replication(data_root)["jaccard"]
    return Concordance(
        n_own=n_own,
        n_total=n_total,
        ci_low=ci.low,
        ci_high=ci.high,
        p_value=test.pvalue,
        replication_low=float(jaccard.min()),
        replication_median=float(jaccard.median()),
        replication_high=float(jaccard.max()),
    )


def draw_donor_concordance(ax: Axes, conc: Concordance) -> None:
    """Draw observed and chance own-donor rates.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    conc : Concordance
        Own-donor rate, binomial interval, null comparison, and replication ceiling.
    """
    obs, chance = 100 * conc.rate, 100 * conc.chance
    err = np.array([[obs - 100 * conc.ci_low], [100 * conc.ci_high - obs]])

    ax.bar(0, obs, width=0.52, color=IG_PRIVATE_COLOR, linewidth=0)
    ax.errorbar(
        0,
        obs,
        yerr=err,
        fmt="none",
        ecolor=TEXT_COLOR,
        elinewidth=LINE_LARGE,
        capsize=2.2,
        capthick=LINE_LARGE,
    )
    ax.bar(1, chance, width=0.52, color=CHANCE_COLOR, alpha=0.35, linewidth=0)

    ax.axhline(chance, color=CHANCE_COLOR, lw=LINE_LARGE, ls=(0, (3, 2)), zorder=0)
    ax.text(
        1.42,
        chance + 0.5,
        f"chance {chance:.1f}%",
        ha="right",
        va="bottom",
        fontsize=FONT_SMALL,
        color=CHANCE_COLOR,
    )

    ceiling_low, ceiling_high = 100 * conc.replication_low, 100 * conc.replication_high
    ax.axhspan(ceiling_low, ceiling_high, color=CANONICAL_COLOR, alpha=0.13, linewidth=0, zorder=0)
    ax.axhline(100 * conc.replication_median, color=CANONICAL_COLOR, lw=LINE_MEDIUM, ls=(0, (1, 1.6)), zorder=0)
    ax.text(
        -0.5,
        ceiling_high + 1.0,
        f"same-donor prep agreement {ceiling_low:.0f}-{ceiling_high:.0f}%",
        ha="left",
        va="bottom",
        fontsize=FONT_SMALL,
        color=CANONICAL_COLOR,
    )

    ax.text(
        0,
        100 * conc.ci_high + 1.2,
        f"{obs:.1f}%\n{conc.n_own}/{conc.n_total}",
        ha="center",
        va="bottom",
        fontsize=TITLE_SIZE,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
        linespacing=1.5,
    )
    ax.text(
        0.60,
        obs + 11,
        f"{conc.enrichment:.2f}×\np = {conc.p_value:.1e}",  # noqa: RUF001  typographic multiplication sign
        ha="left",
        va="center",
        fontsize=FONT_SMALL,
        color=TEXT_COLOR,
        linespacing=1.3,
    )

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, ceiling_high + 9)
    ax.set_xticks([0, 1], ["observed", "expected"])
    ax.set_ylabel("Detected in owner (%)", fontsize=Y_LABEL_SIZE)
    set_panel_title(ax.get_figure(), ax, "Private IG donor match", pad_pt=4, fontsize=TITLE_SIZE)
    ax.tick_params(axis="both", length=2.5, width=LINE_MEDIUM, pad=1.5, labelsize=TICK_LABEL_SIZE)
    _despine(ax)


@app.command("ig-donor-concordance")
def ig_donor_concordance(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render own-donor concordance against the 1/18 chance baseline.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory.
    out_dir : Path
        Panel output directory.
    """
    conc = load_concordance(data_root)
    fig, axm = create_figure(figsize=("0.33", "0.25"))
    ax = axm.next()
    draw_donor_concordance(ax, conc)
    save_panel(fig, out_dir, "ig_donor_concordance")
    logger.info(
        "Own-donor {}/{} = {:.2f}% (95% CI {:.2f}-{:.2f}%), {:.2f}x chance, p = {:.3e}",
        conc.n_own,
        conc.n_total,
        100 * conc.rate,
        100 * conc.ci_low,
        100 * conc.ci_high,
        conc.enrichment,
        conc.p_value,
    )


def load_ig_donor_spread(data_root: Path) -> pd.Series:
    """Count IG peptides by the number of donor repertoires carrying them.

    Parameters
    ----------
    data_root
        Cohort figure-data directory holding ``personal_origins/``.

    Returns
    -------
    pandas.Series
        Peptide counts indexed by ``n_donors_origin`` over the full 1..18 range.
    """
    table = pd.read_csv(
        data_root / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv",
        sep="\t",
        usecols=["origin", "n_donors_origin"],
    )
    ig = table[table["origin"] == "IG"]
    return ig["n_donors_origin"].value_counts().reindex(range(1, N_DONORS + 1), fill_value=0)


def draw_donor_spread(ax: Axes, spread: pd.Series) -> None:
    """Draw the IG per-peptide donor-sharing histogram.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    spread : pandas.Series
        Peptide counts indexed by the number of donor repertoires.
    """
    counts = spread.to_numpy()
    colors = [IG_PRIVATE_COLOR if n == 1 else IG_PUBLIC_COLOR for n in spread.index]
    ax.bar(spread.index, counts, width=0.78, color=colors, linewidth=0)

    top = int(counts.max())

    ax.set_xlim(0.4, N_DONORS + 0.6)
    ax.set_ylim(0, top * 1.06)
    ax.set_xticks((1, 6, 12, N_DONORS))
    ax.set_xlabel("Donor repertoires carrying the peptide", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("IG peptides", fontsize=Y_LABEL_SIZE)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1000:g}k" if y >= 1000 else f"{y:.0f}"))
    ax.tick_params(axis="both", length=2.5, width=LINE_MEDIUM, pad=1.5, labelsize=TICK_LABEL_SIZE)
    # An axes-level title so the composite reserves and moves it with this cell; the standalone
    # command re-places it at the figure-wide inset afterwards.
    ax.set_title(IG_DONOR_SPREAD_TITLE, loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0, fontsize=TITLE_SIZE)
    _despine(ax)


@app.command("ig-donor-spread")
def ig_donor_spread(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the IG donor-sharing histogram.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory.
    out_dir : Path
        Panel output directory.
    """
    spread = load_ig_donor_spread(data_root)
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    ax = axm.next()
    draw_donor_spread(ax, spread)
    set_panel_title(fig, ax, IG_DONOR_SPREAD_TITLE, fontsize=TITLE_SIZE)
    pin_panel_axes(fig, ax)
    save_panel(fig, out_dir, "ig_donor_spread")
    logger.info("IG peptides {:,}; private (n=1) {:,}", int(spread.sum()), int(spread.loc[1]))


if __name__ == "__main__":
    app()
