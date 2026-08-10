"""Render the three IG-antibody panels for the 18-donor plasma holdout cohort.

Each Typer command emits ONE unlettered panel as ``.pdf`` + ``.png`` into
``<data-root>/panels``:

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
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.stats import binomtest

mpl.use("Agg")

app = typer.Typer(add_completion=False)

DEFAULT_DATA_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout")

N_DONORS = 18

# Paul Tol "bright", matching dark_proteome.DARK_GROUPS / CANONICAL_COLOR so the IG
# panels sit next to the dark-proteome Sankey without a palette change.
CANONICAL_COLOR = "#9aa7b1"
DARK_TRUNK_COLOR = "#5a6b78"
TOTAL_COLOR = "#3f3f3f"
VARIANT_COLOR = "#228833"
IG_PUBLIC_COLOR = "#4477AA"
IG_PRIVATE_COLOR = "#EE6677"
CHANCE_COLOR = "#AA3377"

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


def _apply_style() -> None:
    """Apply the paper panel style (DejaVu Sans, ~6.8 pt, embedded TrueType fonts)."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": TOTAL_COLOR,
            "axes.labelcolor": TOTAL_COLOR,
            "axes.edgecolor": TOTAL_COLOR,
            "savefig.dpi": 300,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )


def _despine(ax: mpl.axes.Axes, *, left: bool = False) -> None:
    """Hide the top/right spines (and the left one when ``left`` is set)."""
    for side in ("top", "right", *(("left",) if left else ())):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_linewidth(0.6)


def _save(fig: mpl.figure.Figure, out_dir: Path, stem: str) -> None:
    """Write ``fig`` as ``<out_dir>/<stem>.pdf`` and ``.png`` (300 dpi), then close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("Wrote {}/{}.{{pdf,png}}", out_dir, stem)


@dataclass(frozen=True)
class ExplainedSplit:
    """The explained-peptide split, one entry per bar segment."""

    labels: list[str]
    counts: list[int]
    colors: list[str]

    @property
    def total(self) -> int:
        """Total explained peptides."""
        return sum(self.counts)

    @property
    def ig(self) -> int:
        """Peptides explained by an IG repertoire (public + private)."""
        return sum(n for label, n in zip(self.labels, self.counts, strict=True) if label in IG_LABELS)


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
    labels, counts, colors = [], [], []
    for label, strata, color in EXPLAINED_STRATA:
        missing = [s for s in strata if s not in division.index]
        if missing:
            raise ValueError(f"cohort_division.tsv is missing strata {missing}")
        labels.append(label)
        counts.append(int(division[strata].sum()))
        colors.append(color)
    return ExplainedSplit(labels=labels, counts=counts, colors=colors)


def draw_origin_shares(ax: mpl.axes.Axes, split: ExplainedSplit) -> None:
    """Draw the explained-origin stacked bar with the IG majority bracketed."""
    left = 0.0
    tiny_cut = 0.02 * split.total  # below this a segment is sub-pixel and needs a leader
    narrow_cut = 0.12 * split.total  # above this the label fits on one line inside the bar
    ig_span: list[float] = []
    for label, n, color in zip(split.labels, split.counts, split.colors, strict=True):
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
                fontsize=6.4,
                color="white",
                fontweight="bold",
                linespacing=1.15,
            )
        else:
            # Widthless slivers: mark the position with a tick, carry the count in text.
            ax.plot([center, center], [-0.25, 0.42], color=color, lw=1.0, solid_capstyle="butt", zorder=3)
            ax.annotate(
                f"{label} {n:,}",
                xy=(center, 0.42),
                xytext=(center, 0.70),
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "shrinkA": 0, "shrinkB": 0},
            )
        left += n

    # Bracket the two IG segments: the panel exists to make this share obvious.
    x0, x1 = min(ig_span), max(ig_span)
    y = -0.42
    ax.plot([x0, x1], [y, y], color=IG_PRIVATE_COLOR, lw=0.9, solid_capstyle="butt")
    for x in (x0, x1):
        ax.plot([x, x], [y, y + 0.07], color=IG_PRIVATE_COLOR, lw=0.9, solid_capstyle="butt")
    share = 100 * split.ig / split.total
    ax.text(
        (x0 + x1) / 2,
        y - 0.08,
        f"IG antibody repertoire: {split.ig:,} / {split.total:,} explained ({share:.1f}%)",
        ha="center",
        va="top",
        fontsize=6.9,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
    )

    ax.set_xlim(0, split.total)
    ax.set_ylim(-0.80, 1.02)
    ax.set_yticks([])
    ax.set_xlabel("Peptides at 1% DIA-NN FDR")
    ax.xaxis.set_major_locator(MultipleLocator(2000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0"))
    ax.tick_params(axis="x", length=2.5, width=0.6, pad=1.5)
    _despine(ax, left=True)


@app.command("ig-origin-shares")
def ig_origin_shares(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path | None = typer.Option(None, help="Panel output directory (default <data-root>/panels)."),
) -> None:
    """Render the explained-origin share panel (IG majority of explained peptides)."""
    _apply_style()
    split = load_explained_split(data_root)
    fig, ax = plt.subplots(figsize=(5.2, 1.45))
    draw_origin_shares(ax, split)
    _save(fig, out_dir or data_root / "panels", "ig_origin_shares")
    logger.info("Explained {:,} peptides; IG {:,} ({:.2f}%)", split.total, split.ig, 100 * split.ig / split.total)


@dataclass(frozen=True)
class Concordance:
    """Own-donor detection rate of singly-detected private IG peptides."""

    n_own: int
    n_total: int
    ci_low: float
    ci_high: float
    p_value: float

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
    null "detected in the owner" is a one-in-18 draw.

    Parameters
    ----------
    data_root
        Cohort figure-data directory holding ``personal_origins/``.

    Returns
    -------
    Concordance
        Counts, Clopper-Pearson 95% interval and exact binomial p-value.
    """
    table = pd.read_csv(data_root / "personal_origins" / "private_concordance.tsv", sep="\t")
    single = table[(table["origin"] == "IG") & (table["sharing"] == "private") & (table["n_donors_detected"] == 1)]
    n_own = int(single["owner_detected"].sum())
    n_total = len(single)
    test = binomtest(n_own, n_total, 1 / N_DONORS)
    ci = test.proportion_ci(confidence_level=0.95)
    return Concordance(n_own=n_own, n_total=n_total, ci_low=ci.low, ci_high=ci.high, p_value=test.pvalue)


def draw_donor_concordance(ax: mpl.axes.Axes, conc: Concordance) -> None:
    """Draw observed vs chance own-donor rate with a binomial 95% interval."""
    obs, chance = 100 * conc.rate, 100 * conc.chance
    err = np.array([[obs - 100 * conc.ci_low], [100 * conc.ci_high - obs]])

    ax.bar(0, obs, width=0.52, color=IG_PRIVATE_COLOR, linewidth=0)
    ax.errorbar(0, obs, yerr=err, fmt="none", ecolor=TOTAL_COLOR, elinewidth=0.8, capsize=2.2, capthick=0.8)
    ax.bar(1, chance, width=0.52, color=CHANCE_COLOR, alpha=0.35, linewidth=0)

    ax.axhline(chance, color=CHANCE_COLOR, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(
        1.42,
        chance + 0.5,
        f"chance 1/{N_DONORS} = {chance:.1f}%",
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=CHANCE_COLOR,
    )

    ax.text(
        0,
        100 * conc.ci_high + 1.2,
        f"{obs:.1f}%\n{conc.n_own}/{conc.n_total}",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
        linespacing=1.15,
    )
    ax.text(
        0.60,
        (obs + chance) / 2,
        f"{conc.enrichment:.2f}× enrichment\np = {conc.p_value:.1e}",  # noqa: RUF001  typographic multiplication sign
        ha="left",
        va="center",
        fontsize=6.4,
        color=TOTAL_COLOR,
        linespacing=1.2,
    )

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 100 * conc.ci_high + 5)
    ax.set_xticks([0, 1], ["observed", "expected"])
    ax.set_ylabel("Detected in the donor whose\nrepertoire carries it (%)")
    ax.set_title("Private IG peptides detected in exactly one donor", fontsize=7.0, loc="left", pad=4)
    ax.tick_params(axis="both", length=2.5, width=0.6, pad=1.5)
    _despine(ax)


@app.command("ig-donor-concordance")
def ig_donor_concordance(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path | None = typer.Option(None, help="Panel output directory (default <data-root>/panels)."),
) -> None:
    """Render the own-donor concordance panel against the 1/18 chance baseline."""
    _apply_style()
    conc = load_concordance(data_root)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    draw_donor_concordance(ax, conc)
    _save(fig, out_dir or data_root / "panels", "ig_donor_concordance")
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
    return ig["n_donors_origin"].value_counts().reindex(range(1, N_DONORS + 1), fill_value=0).sort_index()


def draw_donor_spread(ax: mpl.axes.Axes, spread: pd.Series) -> None:
    """Draw the IG per-peptide donor-sharing histogram, private bar highlighted."""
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
        fontsize=6.4,
        color=IG_PRIVATE_COLOR,
        fontweight="bold",
        linespacing=1.2,
        arrowprops={"arrowstyle": "-", "color": IG_PRIVATE_COLOR, "lw": 0.6, "shrinkA": 1, "shrinkB": 1},
    )
    ax.annotate(
        f"public {public:,} — shared germline framework\n({int(counts[-1]):,} carried by all {N_DONORS} donors)",
        xy=(N_DONORS - 0.5, counts[-1] * 0.96),
        xytext=(15.2, top * 0.99),
        ha="right",
        va="top",
        fontsize=6.4,
        color=IG_PUBLIC_COLOR,
        linespacing=1.2,
        arrowprops={"arrowstyle": "-", "color": IG_PUBLIC_COLOR, "lw": 0.6, "shrinkA": 1, "shrinkB": 1},
    )

    ax.set_xlim(0.4, N_DONORS + 0.6)
    ax.set_ylim(0, top * 1.06)
    ax.set_xticks(range(1, N_DONORS + 1))
    ax.set_xlabel("Donor repertoires carrying the peptide")
    ax.set_ylabel("IG peptides")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1000:g}k" if y >= 1000 else f"{y:.0f}"))
    ax.tick_params(axis="both", length=2.5, width=0.6, pad=1.5, labelsize=6.2)
    _despine(ax)


@app.command("ig-donor-spread")
def ig_donor_spread(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path | None = typer.Option(None, help="Panel output directory (default <data-root>/panels)."),
) -> None:
    """Render the IG donor-sharing histogram (private n = 1 versus public tail)."""
    _apply_style()
    spread = load_ig_donor_spread(data_root)
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    draw_donor_spread(ax, spread)
    _save(fig, out_dir or data_root / "panels", "ig_donor_spread")
    logger.info("IG peptides {:,}; private (n=1) {:,}", int(spread.sum()), int(spread.loc[1]))


if __name__ == "__main__":
    app()
