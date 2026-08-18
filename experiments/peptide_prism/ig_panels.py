"""Render the three IG-antibody panels for the 18-donor plasma holdout cohort.

Each Typer command emits one unlettered ``.pdf``, ``.png``, and self-contained
``.html`` panel into ``runs/peptide_prism/plasma_panels``:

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
from alphanovo.utils.figures.figure import create_figure
from experiments.peptide_prism.panel_output import save_panel
from experiments.peptide_prism.panel_style import (
    CANONICAL_COLOR,
    CHANCE_COLOR,
    DARK_TRUNK_COLOR,
    DEFAULT_OUT_DIR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    TEXT_COLOR,
    VARIANT_COLOR,
)
from experiments.peptide_prism.plasma_panel_data import DEFAULT_DATA_ROOT, N_DONORS, load_private_ig
from experiments.peptide_prism.plasma_sample_panels import _prep_replication

mpl.use("Agg")

app = typer.Typer(add_completion=False)


FONT_MEDIUM = plot_settings.font_sizes["medium"]
FONT_LARGE = plot_settings.font_sizes["large"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_LARGE = plot_settings.linewidths["large"]


# Explained strata of cohort_division.tsv, in left-to-right bar order. The unexplained
# stratum is deliberately absent: this panel divides only what an origin explains.
EXPLAINED_STRATA: list[tuple[str, list[str], str]] = [
    (
        "Canonical CDS",
        ["human canonical (SwissProt reference)", "human canonical (genome CDS, not in SwissProt)"],
        CANONICAL_COLOR,
    ),
    ("Variant", ["human variant - public", "human variant - private"], VARIANT_COLOR),
    ("IG public", ["IG public"], IG_PUBLIC_COLOR),
    ("IG private", ["IG private"], IG_PRIVATE_COLOR),
    ("Dark", ["dark proteome (cryptic genomic)"], DARK_TRUNK_COLOR),
]
IG_LABELS = ("IG public", "IG private")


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
                fontsize=FONT_MEDIUM,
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
        fontsize=FONT_LARGE,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
    )

    ax.set_xlim(0, split.total)
    # Keep tiny-segment labels inside the axes.
    ax.set_ylim(-0.80, 0.83)
    ax.set_yticks([])
    ax.set_xlabel("Peptides at 1% DIA-NN FDR")
    ax.xaxis.set_major_locator(MultipleLocator(2000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0"))
    ax.tick_params(axis="x", length=2.5, width=LINE_MEDIUM, pad=1.5)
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
    jaccard = _prep_replication(data_root)["jaccard"]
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
        fontsize=FONT_MEDIUM,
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
        fontsize=FONT_MEDIUM,
        color=CANONICAL_COLOR,
    )

    ax.text(
        0,
        100 * conc.ci_high + 1.2,
        f"{obs:.1f}%\n{conc.n_own}/{conc.n_total}",
        ha="center",
        va="bottom",
        fontsize=FONT_LARGE,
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
        fontsize=FONT_MEDIUM,
        color=TEXT_COLOR,
        linespacing=1.3,
    )

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, ceiling_high + 9)
    ax.set_xticks([0, 1], ["observed", "expected"])
    ax.set_ylabel("Detected in owner (%)")
    ax.set_title("Private IG donor match", fontsize=FONT_LARGE, loc="left", pad=4)
    ax.tick_params(axis="both", length=2.5, width=LINE_MEDIUM, pad=1.5, labelsize=FONT_MEDIUM)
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
        data_root / "personal_origins" / "peptide_origins.tsv",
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

    private, public = int(counts[0]), int(counts[1:].sum())
    top = int(counts.max())
    ax.annotate(
        f"private\n{private:,}",
        xy=(1.42, private * 0.98),
        xytext=(2.5, top * 0.99),
        ha="left",
        va="top",
        fontsize=FONT_MEDIUM,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
        linespacing=1.4,
        arrowprops={"arrowstyle": "-", "color": IG_PRIVATE_COLOR, "lw": LINE_MEDIUM, "shrinkA": 1, "shrinkB": 1},
    )
    ax.annotate(
        f"public {public:,}\nall {N_DONORS}: {int(counts[-1]):,}",
        xy=(N_DONORS - 0.5, counts[-1] * 0.96),
        xytext=(16.4, top * 0.99),
        ha="right",
        va="top",
        fontsize=FONT_MEDIUM,
        color=IG_PUBLIC_COLOR,
        linespacing=1.4,
        arrowprops={"arrowstyle": "-", "color": IG_PUBLIC_COLOR, "lw": LINE_MEDIUM, "shrinkA": 1, "shrinkB": 1},
    )

    ax.set_xlim(0.4, N_DONORS + 0.6)
    ax.set_ylim(0, top * 1.06)
    ax.set_xticks((1, 6, 12, N_DONORS))
    ax.set_xlabel("Donor repertoires carrying the peptide")
    ax.set_ylabel("IG peptides")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1000:g}k" if y >= 1000 else f"{y:.0f}"))
    ax.tick_params(axis="both", length=2.5, width=LINE_MEDIUM, pad=1.5, labelsize=FONT_MEDIUM)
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
    fig, axm = create_figure(figsize=("0.33", "0.25"))
    ax = axm.next()
    draw_donor_spread(ax, spread)
    save_panel(fig, out_dir, "ig_donor_spread")
    logger.info("IG peptides {:,}; private (n=1) {:,}", int(spread.sum()), int(spread.loc[1]))


if __name__ == "__main__":
    app()
