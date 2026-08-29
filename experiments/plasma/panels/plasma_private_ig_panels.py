"""Render private-IG donor matching panels for the plasma cohort.

Each Typer command reads the validated ``private_concordance.tsv`` table and
writes one unlettered PDF, PNG, and self-contained HTML panel.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.optimize import linear_sum_assignment

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import stylize
from experiments.plasma.panels.figure import create_figure, set_panel_title
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CHANCE_COLOR,
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    OWNER_ABSENT_COLOR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT, load_private_ig
from experiments.plasma.plasma_config import DONORS, N_DONORS

mpl.use("Agg")

app = typer.Typer(add_completion=False)
DONOR_TICK_LABELS = tuple(donor.removeprefix("Ind") for donor in DONORS)

FONT_SMALL = plot_settings.font_sizes["small"]
LINE_SMALL = plot_settings.linewidths["small"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_LARGE = plot_settings.linewidths["large"]


def _owner_detection_matrix(private: pd.DataFrame) -> pd.DataFrame:
    detected = private.assign(detected_donor=private["detected_by"].str.split(";")).explode("detected_donor")
    matrix = pd.crosstab(detected["origin_donors"], detected["detected_donor"])
    matrix = matrix.reindex(index=DONORS, columns=DONORS, fill_value=0)
    expected = int(private["n_donors_detected"].sum())
    observed = int(matrix.to_numpy().sum())
    if observed != expected:
        raise ValueError(f"owner-detection matrix has {observed} calls; expected {expected}")
    return matrix


def _outline_count_cell(
    ax: Axes,
    *,
    column: int,
    row: int,
    count: int,
    text_threshold: float | None,
) -> None:
    ax.add_patch(
        Rectangle(
            (column - 0.5, row - 0.5),
            1,
            1,
            fill=False,
            edgecolor=IG_PRIVATE_COLOR,
            linewidth=LINE_LARGE,
        )
    )
    if text_threshold is None:
        return
    ax.text(
        column,
        row,
        f"{count}",
        ha="center",
        va="center",
        color="white" if count > text_threshold else TEXT_COLOR,
        fontsize=FONT_SMALL,
    )


def _draw_owner_heatmap(matrix: pd.DataFrame) -> Figure:
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    ax = axm.next()
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", interpolation="nearest", aspect="equal", vmin=0)

    for index, count in enumerate(np.diag(values)):
        # The cells cannot hold readable numbers at this width, so the colour scale carries magnitude.
        _outline_count_cell(ax, column=index, row=index, count=int(count), text_threshold=None)

    sparse_ticks = range(0, N_DONORS, 3)
    sparse_labels = [DONOR_TICK_LABELS[index] for index in sparse_ticks]
    ax.set_xticks(sparse_ticks, sparse_labels)
    ax.set_yticks(sparse_ticks, sparse_labels)
    ax.set_xlabel("Plasma donor detecting it", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Repertoire owner", fontsize=Y_LABEL_SIZE)
    ax.tick_params(axis="both", length=0, pad=1, labelsize=TICK_LABEL_SIZE)
    set_panel_title(fig, ax, "Private IG owner match", fontsize=TITLE_SIZE)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.025)
    colorbar.set_label("Peptides", fontsize=FONT_SMALL)
    colorbar.ax.tick_params(labelsize=TICK_LABEL_SIZE, width=LINE_SMALL, length=2)
    return fig


@app.command("private-owner-heatmap")
def private_owner_heatmap(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the private-IG repertoire-owner by plasma-detection matrix.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    private = load_private_ig(data_root)
    matrix = _owner_detection_matrix(private)
    save_panel(_draw_owner_heatmap(matrix), out_dir, "plasma_private_ig_owner_heatmap")
    logger.info(
        "Private IG detections: {:,}; owner diagonal: {:,}", int(matrix.to_numpy().sum()), int(np.trace(matrix))
    )


@dataclass(frozen=True)
class OwnerRankEnrichment:
    """Where the true repertoire owner ranks, and how enriched the diagonal is.

    Attributes
    ----------
    ranks : numpy.ndarray
        Per-donor rank of the diagonal cell within its own row; 1 is the best (row maximum).
    expected : numpy.ndarray
        Per-donor expected diagonal count under row/column independence (``row_sum * col_sum /
        grand_total``, the standard contingency-table expectation), not conditioned on rank.
    observed : numpy.ndarray
        Per-donor observed diagonal count.
    """

    ranks: np.ndarray
    expected: np.ndarray
    observed: np.ndarray

    def hit_rate(self, k: int) -> float:
        """Share of donors whose own-repertoire cell ranks in the top ``k`` of its row."""
        return float((self.ranks <= k).mean())

    @property
    def fold(self) -> float:
        """Aggregate observed-over-expected ratio on the diagonal."""
        return float(self.observed.sum() / self.expected.sum())


def owner_rank_enrichment(matrix: pd.DataFrame) -> OwnerRankEnrichment:
    """Compute each donor's row-rank and diagonal enrichment against row/column independence.

    Rank and enrichment are different questions: rank asks whether the diagonal is the single
    best cell in its row, enrichment asks whether it is larger than the row and column totals
    alone would predict. A donor can fail the first and still pass the second.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Owner-by-detector count matrix from :func:`_owner_detection_matrix`.

    Returns
    -------
    OwnerRankEnrichment
        Per-donor rank and observed/expected diagonal counts.
    """
    values = matrix.to_numpy()
    diag = np.diag(values)
    ranks = np.array([int((values[i, :] > diag[i]).sum()) + 1 for i in range(len(values))])
    row_sums, col_sums = values.sum(axis=1), values.sum(axis=0)
    expected = row_sums * col_sums / values.sum()
    return OwnerRankEnrichment(ranks=ranks, expected=expected, observed=diag.astype(float))


@dataclass(frozen=True)
class OwnerAssignment:
    """Maximum-count matching of repertoires to plasma samples, and how unique it is.

    Attributes
    ----------
    assignment : tuple[int, ...]
        Detector column index picked for each owner row by the maximum-count matching.
    score : int
        Detections summed over the picked cells.
    identity_score : int
        Detections summed over the identity roster, the diagonal total.
    identity_optimal : bool
        Whether the identity roster attains ``score``. Tested on the score rather than on
        ``assignment`` so that an identity roster tied with some other permutation still counts
        as recovering the known labels.
    n_identity_pairs : int
        Donors that ``assignment`` pairs with their own plasma.
    best_alternative : tuple[int, ...]
        Highest-scoring assignment that departs from the identity roster for at least one donor.
        It coincides with ``assignment`` whenever the identity roster is not optimal.
    best_alternative_score : int
        Detections summed over ``best_alternative``.
    row_maximum : numpy.ndarray
        Per donor, whether the paired cell ties or beats every other cell in its own row.
    column_maximum : numpy.ndarray
        Per donor, whether the paired cell ties or beats every other cell in its own column.
    """

    assignment: tuple[int, ...]
    score: int
    identity_score: int
    identity_optimal: bool
    n_identity_pairs: int
    best_alternative: tuple[int, ...]
    best_alternative_score: int
    row_maximum: np.ndarray
    column_maximum: np.ndarray

    @property
    def margin(self) -> int:
        """Detection advantage of the optimal assignment over the best departing one."""
        return self.score - self.best_alternative_score


def owner_assignment(matrix: pd.DataFrame) -> OwnerAssignment:
    """Solve the maximum-count repertoire-to-plasma matching and test the identity roster.

    Rows are repertoire owners and columns are the plasma samples that detected the peptide, so
    the two marginals answer different questions. Asking whether the paired repertoire was the
    best explanation for a donor's plasma holds the plasma sample fixed and varies the candidate
    repertoire, which compares cells **within a column**; the column maximum is therefore the
    count the manuscript sentence needs. The row maximum, which
    :func:`owner_rank_enrichment` ranks, holds the repertoire fixed and asks which plasma sample
    detected it best. Column counts are the harder test here because repertoire size varies by
    an order of magnitude across donors, so a large private-IG set pulls its whole row up and can
    dominate several columns at once.

    The best alternative is the best assignment that departs from the identity roster for at
    least one donor. Any such assignment leaves some diagonal cell ``(k, k)`` unused, so
    forbidding one diagonal cell at a time and maximising over the ``n`` solves is exact. A cell
    is forbidden by scoring it below the negated grand total, which no assignment over the
    non-negative remainder of the matrix can recover from, rather than with a non-finite value
    that :func:`scipy.optimize.linear_sum_assignment` rejects.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Owner-by-detector count matrix from :func:`_owner_detection_matrix`.

    Returns
    -------
    OwnerAssignment
        Optimal assignment, its best departing rival, and the per-donor row and column maxima.
    """
    values = matrix.to_numpy().astype(np.int64)
    n = len(values)
    rows, cols = linear_sum_assignment(values, maximize=True)
    if not np.array_equal(rows, np.arange(n)):
        raise ValueError(f"assignment covered rows {rows.tolist()}; expected every owner once")
    if values.min() < 0:
        raise ValueError(f"owner-detection matrix holds a negative count ({values.min()})")
    forbidden = -(int(values.sum()) + 1)
    best_alternative, best_alternative_score = None, None
    for donor in range(n):
        penalised = values.copy()
        penalised[donor, donor] = forbidden
        _, alt_cols = linear_sum_assignment(penalised, maximize=True)
        if alt_cols[donor] == donor:
            raise ValueError(f"forbidding cell ({donor}, {donor}) failed to exclude it")
        alt_score = int(values[np.arange(n), alt_cols].sum())
        if best_alternative_score is None or alt_score > best_alternative_score:
            best_alternative, best_alternative_score = tuple(int(j) for j in alt_cols), alt_score
    if best_alternative is None or best_alternative_score is None:
        raise ValueError("owner-detection matrix is empty; no alternative assignment exists")
    diag = np.diag(values)
    score = int(values[rows, cols].sum())
    identity_score = int(diag.sum())
    return OwnerAssignment(
        assignment=tuple(int(j) for j in cols),
        score=score,
        identity_score=identity_score,
        identity_optimal=identity_score == score,
        n_identity_pairs=int((cols == np.arange(n)).sum()),
        best_alternative=best_alternative,
        best_alternative_score=best_alternative_score,
        row_maximum=diag >= values.max(axis=1),
        column_maximum=diag >= values.max(axis=0),
    )


def write_owner_assignment_tables(matrix: pd.DataFrame, result: OwnerAssignment, out_dir: Path) -> tuple[Path, Path]:
    """Write the assignment summary and its per-donor detail beside the panel files.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Owner-by-detector count matrix from :func:`_owner_detection_matrix`.
    result : OwnerAssignment
        Matching solved by :func:`owner_assignment`.
    out_dir : Path
        Panel output directory; created if absent.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Paths of the one-row summary table and the per-donor table.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    values = matrix.to_numpy()
    columns = list(matrix.columns)
    detail = pd.DataFrame(
        {
            "owner": list(matrix.index),
            "paired_count": np.diag(values),
            "row_max": values.max(axis=1),
            "column_max": values.max(axis=0),
            "is_row_maximum": result.row_maximum,
            "is_column_maximum": result.column_maximum,
            "assigned_detector": [columns[j] for j in result.assignment],
            "assigned_count": [values[i, j] for i, j in enumerate(result.assignment)],
            "alternative_detector": [columns[j] for j in result.best_alternative],
            "alternative_count": [values[i, j] for i, j in enumerate(result.best_alternative)],
        }
    )
    detail_path = out_dir / "plasma_private_ig_owner_assignment_by_donor.tsv"
    detail.to_csv(detail_path, sep="\t", index=False)
    summary = pd.DataFrame(
        [
            {
                "n_donors": len(values),
                "assignment_score": result.score,
                "identity_score": result.identity_score,
                "identity_optimal": result.identity_optimal,
                "n_identity_pairs": result.n_identity_pairs,
                "best_alternative_score": result.best_alternative_score,
                "score_margin": result.margin,
                "n_row_maximum": int(result.row_maximum.sum()),
                "n_column_maximum": int(result.column_maximum.sum()),
            }
        ]
    )
    summary_path = out_dir / "plasma_private_ig_owner_assignment.tsv"
    summary.to_csv(summary_path, sep="\t", index=False)
    return summary_path, detail_path


def _draw_rank_curve(ax: Axes, result: OwnerRankEnrichment) -> None:
    ks = np.arange(1, N_DONORS + 1)
    hit_rate = np.array([result.hit_rate(int(k)) for k in ks]) * 100
    chance = ks / N_DONORS * 100
    ax.plot(ks, hit_rate, color=IG_PRIVATE_COLOR, lw=LINE_LARGE, marker="o", markersize=2.6, zorder=3)
    ax.plot(ks, chance, color=CHANCE_COLOR, lw=LINE_MEDIUM, ls=(0, (3, 2)), zorder=2)
    offsets = {1: (-2, 6, "center", "bottom"), 2: (0, 6, "center", "bottom"), 3: (0, -6, "center", "top")}
    for k, (dx, dy, ha, va) in offsets.items():
        ax.annotate(
            f"{hit_rate[k - 1]:.0f}%",
            (k, hit_rate[k - 1]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            va=va,
            fontsize=FONT_SMALL,
            color=IG_PRIVATE_COLOR,
        )
    ax.text(N_DONORS, chance[-1] - 6, "chance = k / 18", ha="right", va="top", fontsize=FONT_SMALL, color=CHANCE_COLOR)
    ax.set_xlim(0.5, N_DONORS + 0.5)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Rank cutoff k", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Own repertoire in top k (%)", fontsize=Y_LABEL_SIZE)
    set_panel_title(ax.get_figure(), ax, "Owner rank", pad_pt=4, fontsize=TITLE_SIZE)
    ax.tick_params(axis="both", length=2.5, width=LINE_MEDIUM, pad=1.5)
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)


def _draw_enrichment_by_donor(ax: Axes, result: OwnerRankEnrichment) -> None:
    ratio = result.observed / result.expected
    colors = [IG_PRIVATE_COLOR if r >= 1 else OWNER_ABSENT_COLOR for r in ratio]
    x = np.arange(N_DONORS)
    ax.bar(x, ratio, color=colors, width=0.7, linewidth=0)
    ax.axhline(1.0, color=TEXT_COLOR, lw=LINE_SMALL, ls=(0, (2, 1.5)), zorder=0)
    ax.set_xticks(x, DONOR_TICK_LABELS)
    ax.set_xlabel("Repertoire owner", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Diagonal / expected", fontsize=Y_LABEL_SIZE)
    # This axes is the right-hand column of a two-column panel, so its header is a column header
    # rather than the panel title: the stamped letter and `set_panel_title` belong to the left
    # column, and a figure-left inset here would put this text over the rank curve.
    ax.set_title("Per-donor enrichment", fontsize=TITLE_SIZE, loc="left", pad=4)
    below = int((ratio < 1).sum())
    ax.text(
        N_DONORS - 1,
        float(ratio.max()) * 0.94,
        f"{result.fold:.2f}\u00d7 overall\n{below}/{N_DONORS} below chance",
        ha="right",
        va="top",
        fontsize=FONT_SMALL,
        color=TEXT_COLOR,
        linespacing=1.4,
    )
    ax.tick_params(axis="both", length=2.5, width=LINE_MEDIUM, pad=1.5)
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)


def _draw_owner_rank_enrichment(matrix: pd.DataFrame) -> Figure:
    """Draw the owner-rank hit-rate curve beside per-donor diagonal enrichment.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Owner-by-detector count matrix from :func:`_owner_detection_matrix`.

    Returns
    -------
    matplotlib.figure.Figure
        Two-panel figure: rank cutoff on the left, per-donor enrichment ratio on the right.
    """
    result = owner_rank_enrichment(matrix)
    fig, axm = create_figure(ncols=2, figsize=("0.75", "0.25"), width_ratios=[1, 1.3])
    _draw_rank_curve(axm.next(), result)
    _draw_enrichment_by_donor(axm.next(), result)
    return fig


@app.command("private-owner-rank")
def private_owner_rank(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render owner-rank hit rate and per-donor diagonal enrichment, and solve the owner matching.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    private = load_private_ig(data_root)
    matrix = _owner_detection_matrix(private)
    result = owner_rank_enrichment(matrix)
    save_panel(_draw_owner_rank_enrichment(matrix), out_dir, "plasma_private_ig_owner_rank")
    logger.info(
        "Top-1/2/3 hit rate {:.1%}/{:.1%}/{:.1%}; diagonal {:.0f} vs expected {:.1f} ({:.2f}x); {} of {} below chance",
        result.hit_rate(1),
        result.hit_rate(2),
        result.hit_rate(3),
        result.observed.sum(),
        result.expected.sum(),
        result.fold,
        int((result.observed / result.expected < 1).sum()),
        N_DONORS,
    )
    matching = owner_assignment(matrix)
    summary_path, detail_path = write_owner_assignment_tables(matrix, matching, out_dir)
    logger.info(
        "Maximum-count assignment {} pairing {} of {} donors with their own plasma; identity roster scores {} "
        "and is {}; best assignment departing from the identity roster {} (margin {}); paired cell is a possibly "
        "tied maximum of its own row for {} of {} donors and of its own column for {} of {}",
        matching.score,
        matching.n_identity_pairs,
        N_DONORS,
        matching.identity_score,
        "optimal" if matching.identity_optimal else "NOT optimal",
        matching.best_alternative_score,
        matching.margin,
        int(matching.row_maximum.sum()),
        N_DONORS,
        int(matching.column_maximum.sum()),
        N_DONORS,
    )
    logger.info("Wrote {} and {}", summary_path, detail_path)


def _owner_concordance(private: pd.DataFrame) -> pd.DataFrame:
    single = private[private["n_donors_detected"] == 1]
    summary = single.groupby("origin_donors", observed=True).agg(
        total=("peptide", "size"),
        owner=("owner_detected", "sum"),
    )
    summary = summary.reindex(DONORS)
    if summary.isna().any().any():
        missing = summary.index[summary["total"].isna()].tolist()
        raise ValueError(f"donors lack single-detection private IG peptides: {missing}")
    summary["rate"] = summary["owner"] / summary["total"]
    return summary


def _draw_owner_concordance(summary: pd.DataFrame) -> Figure:
    fig, axm = create_figure(figsize=("0.4", "0.33"))
    ax = axm.next()
    y = np.arange(N_DONORS)
    rates = 100 * summary["rate"].to_numpy()
    chance = 100 / N_DONORS

    ax.hlines(y, chance, rates, color=GRID_COLOR, linewidth=LINE_MEDIUM, zorder=1)
    ax.scatter(rates, y, s=plot_settings.marker_sizes["large"], color=IG_PRIVATE_COLOR, linewidths=0, zorder=2)
    for y_pos, rate, owner, total in zip(y, rates, summary["owner"], summary["total"], strict=True):
        ax.text(rate + 1.0, y_pos, f"{int(owner)}/{int(total)}", va="center", fontsize=FONT_SMALL, color=TEXT_COLOR)

    ax.axvline(chance, color=CHANCE_COLOR, linewidth=LINE_MEDIUM, linestyle=(0, (3, 2)))
    ax.text(chance + 0.8, -0.8, "chance 1/18", color=CHANCE_COLOR, fontsize=FONT_SMALL, va="center")
    ax.set_yticks(y, DONOR_TICK_LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, max(55, rates.max() + 8))
    ax.set_xlabel("Detected in repertoire owner (%)", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Repertoire donor", fontsize=Y_LABEL_SIZE)
    set_panel_title(fig, ax, "Private IG peptides detected in one plasma donor", fontsize=TITLE_SIZE)
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


@app.command("private-owner-concordance")
def private_owner_concordance(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render per-donor concordance for private IG peptides detected once.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    summary = _owner_concordance(load_private_ig(data_root))
    save_panel(_draw_owner_concordance(summary), out_dir, "plasma_private_ig_owner_concordance")


def _detection_multiplicity(private: pd.DataFrame) -> pd.DataFrame:
    counts = private.pivot_table(
        index="n_donors_detected",
        columns="owner_detected",
        values="peptide",
        aggfunc="count",
        fill_value=0,
        observed=True,
    )
    counts = counts.reindex(index=range(1, N_DONORS + 1), columns=[False, True], fill_value=0)
    if int(counts.to_numpy().sum()) != len(private):
        raise ValueError("detection-multiplicity counts do not conserve private IG peptides")
    return counts


def _draw_detection_multiplicity(counts: pd.DataFrame) -> Figure:
    fig, axm = create_figure(figsize=("0.4", "0.25"))
    ax = axm.next()
    x = counts.index.to_numpy()
    absent = counts[False].to_numpy()
    included = counts[True].to_numpy()

    ax.bar(x, absent, width=0.78, color=OWNER_ABSENT_COLOR, linewidth=0)
    ax.bar(x, included, bottom=absent, width=0.78, color=IG_PRIVATE_COLOR, linewidth=0)
    ax.text(1, absent[0] / 2, f"{absent[0]:,}", ha="center", va="center", fontsize=FONT_SMALL)
    ax.text(
        1,
        absent[0] + included[0] / 2,
        f"{included[0]:,}",
        ha="center",
        va="center",
        color="white",
        fontsize=FONT_SMALL,
    )
    ax.text(
        0.98,
        0.94,
        "owner included",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=IG_PRIVATE_COLOR,
        fontsize=FONT_SMALL,
    )
    ax.text(
        0.98,
        0.86,
        "owner absent",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=TEXT_COLOR,
        fontsize=FONT_SMALL,
    )
    ax.set_xlim(0.35, N_DONORS + 0.65)
    ax.set_xticks(range(1, N_DONORS + 1, 2))
    ax.set_xlabel("Plasma donors detecting\nprivate IG peptide", linespacing=1.3, fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Private IG peptides", fontsize=Y_LABEL_SIZE)
    set_panel_title(fig, ax, "Detection multiplicity", fontsize=TITLE_SIZE)
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


@app.command("private-detection-multiplicity")
def private_detection_multiplicity(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render detection multiplicity for repertoire-private IG peptides.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    counts = _detection_multiplicity(load_private_ig(data_root))
    save_panel(_draw_detection_multiplicity(counts), out_dir, "plasma_private_ig_detection_multiplicity")


def owned_private_ig_by_donor(private: pd.DataFrame) -> pd.DataFrame:
    """Per-donor private IG ownership, split by whether the owner's own plasma detected it.

    Counts *peptides*, not detection events: ``detected_by`` holds a set of donors per peptide,
    so exploding it and keeping the rows where owner equals detector counts each of an owner's
    peptides at most once. This is deliberately a count rather than a rate -- the per-donor
    own-detection *rate* is already the subject of
    :func:`private_owner_concordance`, computed on the singleton-detected subset, and a second
    rate on a different denominator would read as contradicting it.

    Parameters
    ----------
    private : pandas.DataFrame
        Validated private-IG table from :func:`plasma_panel_data.load_private_ig`.

    Returns
    -------
    pandas.DataFrame
        Indexed by donor, columns ``in_own_plasma``, ``others_only`` and ``owned``.
    """
    detected = private.assign(detected_donor=private["detected_by"].str.split(";")).explode("detected_donor")
    owned = private["origin_donors"].value_counts().reindex(DONORS).fillna(0).astype(int)
    own_hit = detected[detected["origin_donors"] == detected["detected_donor"]]
    in_own = own_hit["origin_donors"].value_counts().reindex(DONORS).fillna(0).astype(int)
    assert int(owned.sum()) == len(private), "every private IG peptide must be owned by exactly one donor"
    assert (in_own <= owned).all(), "a donor cannot detect more of its own peptides than it owns"
    table = pd.DataFrame({"in_own_plasma": in_own, "others_only": owned - in_own, "owned": owned})
    assert (table["in_own_plasma"] + table["others_only"] == table["owned"]).all(), "stack must sum to owned"
    return table


def _draw_private_ig_by_donor(table: pd.DataFrame) -> Figure:
    fig, axm = create_figure(figsize=("single", "0.25"))
    ax = axm.next()
    x = np.arange(N_DONORS)
    ax.bar(x, table["in_own_plasma"], color=IG_PRIVATE_COLOR, linewidth=0, label="detected in own plasma")
    ax.bar(
        x,
        table["others_only"],
        bottom=table["in_own_plasma"],
        color=OWNER_ABSENT_COLOR,
        linewidth=0,
        label="only in other donors' plasma",
    )
    for index, total in enumerate(table["owned"]):
        ax.text(index, total + 3, f"{total}", ha="center", va="bottom", fontsize=FONT_SMALL, color=TEXT_COLOR)
    ax.set_xticks(x, DONOR_TICK_LABELS)
    ax.set_xlim(-0.7, N_DONORS - 0.3)
    ax.set_ylim(0, float(table["owned"].max()) * 1.16)
    ax.set_xlabel("Donor", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Private IG peptides", fontsize=Y_LABEL_SIZE)
    set_panel_title(
        fig, ax, f"Private IG peptides by owning donor (n = {int(table['owned'].sum()):,})", fontsize=TITLE_SIZE
    )
    ax.grid(axis="y", color=GRID_COLOR)
    # Upper right: the tallest bars (Ind2 at 190, Ind11 at 149) sit left of centre, so a
    # left-placed legend collides with their count labels.
    ax.legend(loc="upper right", frameon=False, fontsize=FONT_SMALL, handlelength=0.9, borderpad=0.0)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


@app.command("private-ig-by-donor")
def private_ig_by_donor(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render per-donor private IG ownership, split by own-plasma detection.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    table = owned_private_ig_by_donor(load_private_ig(data_root))
    save_panel(_draw_private_ig_by_donor(table), out_dir, "plasma_private_ig_by_donor")
    logger.info(
        "Private IG per donor: {:,} owned across {} donors; range {} ({}) to {} ({}), median {:.0f}; "
        "{:,} detected in the owner's own plasma",
        int(table["owned"].sum()),
        N_DONORS,
        int(table["owned"].min()),
        table["owned"].idxmin(),
        int(table["owned"].max()),
        table["owned"].idxmax(),
        table["owned"].median(),
        int(table["in_own_plasma"].sum()),
    )


if __name__ == "__main__":
    app()
