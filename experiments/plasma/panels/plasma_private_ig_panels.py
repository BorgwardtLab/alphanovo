"""Render private-IG donor matching panels for the plasma cohort.

Each Typer command reads the validated ``private_concordance.tsv`` table and
writes one unlettered PDF, PNG, and self-contained HTML panel.
"""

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
from alphanovo.utils.figures.figure import create_figure, stylize
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CHANCE_COLOR,
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    OWNER_ABSENT_COLOR,
    TEXT_COLOR,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT, DONORS, N_DONORS, load_private_ig

mpl.use("Agg")

app = typer.Typer(add_completion=False)
DONOR_TICK_LABELS = tuple(donor.removeprefix("Ind") for donor in DONORS)

FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
FONT_LARGE = plot_settings.font_sizes["large"]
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
    fig, axm = create_figure(figsize=("0.33", "0.25"))
    ax = axm.next()
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", interpolation="nearest", aspect="equal", vmin=0)

    for index, count in enumerate(np.diag(values)):
        # At this width a 2 mm cell cannot hold its own number; the colour scale carries magnitude.
        _outline_count_cell(ax, column=index, row=index, count=int(count), text_threshold=None)

    sparse_ticks = range(0, N_DONORS, 3)
    sparse_labels = [DONOR_TICK_LABELS[index] for index in sparse_ticks]
    ax.set_xticks(sparse_ticks, sparse_labels)
    ax.set_yticks(sparse_ticks, sparse_labels)
    ax.set_xlabel("Plasma donor detecting it")
    ax.set_ylabel("Repertoire owner")
    ax.tick_params(axis="both", length=0, pad=1)
    ax.set_title("Private IG owner match", loc="left", fontsize=FONT_LARGE)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.025)
    colorbar.set_label("Peptides", fontsize=FONT_SMALL)
    colorbar.ax.tick_params(labelsize=FONT_SMALL, width=LINE_SMALL, length=2)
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


def _single_detection_matrix(private: pd.DataFrame) -> pd.DataFrame:
    """Count repertoire-private IG peptides detected in exactly one plasma donor."""
    single = private[private["n_donors_detected"] == 1]
    matrix = pd.crosstab(single["origin_donors"], single["detected_by"])
    matrix = matrix.reindex(index=DONORS, columns=DONORS, fill_value=0)
    if int(matrix.to_numpy().sum()) != len(single):
        raise ValueError("single-detection matrix does not conserve private IG peptides")
    return matrix


def _optimal_donor_assignment(matrix: pd.DataFrame) -> pd.Series:
    """Maximize private-IG matches across a one-to-one donor roster."""
    expected_labels = list(DONORS)
    if matrix.index.tolist() != expected_labels or matrix.columns.tolist() != expected_labels:
        raise ValueError("donor-matching matrix must have the canonical donor order on both axes")
    if (matrix < 0).any().any():
        raise ValueError("donor-matching counts must be nonnegative")

    missing_owners = matrix.index[matrix.sum(axis=1) == 0].tolist()
    missing_detectors = matrix.columns[matrix.sum(axis=0) == 0].tolist()
    if missing_owners or missing_detectors:
        raise ValueError(
            "one-to-one donor matching requires evidence for every donor; "
            f"owners={missing_owners}, detectors={missing_detectors}"
        )

    owner_indices, detector_indices = linear_sum_assignment(matrix.to_numpy(), maximize=True)
    assignment = pd.Series(
        matrix.index.to_numpy()[owner_indices],
        index=matrix.columns.to_numpy()[detector_indices],
        name="repertoire_donor",
    ).reindex(matrix.columns)
    if assignment.isna().any() or assignment.nunique() != N_DONORS:
        raise ValueError("donor assignment is not one-to-one")
    return assignment


def _assignment_margin(matrix: pd.DataFrame, assignment: pd.Series) -> int:
    """Return the score gap between the selected roster and its best alternative."""
    values = matrix.to_numpy()
    selected_score = sum(int(matrix.loc[owner, detector]) for detector, owner in assignment.items())
    best_alternative_score = -1
    alternative_values = values.astype(float)
    for detector_index, detector in enumerate(matrix.columns):
        owner_index = matrix.index.get_loc(assignment.loc[detector])
        selected_value = alternative_values[owner_index, detector_index]
        alternative_values[owner_index, detector_index] = -np.inf
        rows, columns = linear_sum_assignment(alternative_values, maximize=True)
        alternative_values[owner_index, detector_index] = selected_value
        best_alternative_score = max(best_alternative_score, int(values[rows, columns].sum()))
    return selected_score - best_alternative_score


def _matched_roster(data_root: Path) -> tuple[pd.DataFrame, pd.Series, int]:
    """Return the private-IG matrix, unique one-to-one roster, and score margin."""
    matrix = _single_detection_matrix(load_private_ig(data_root))
    assignment = _optimal_donor_assignment(matrix)
    margin = _assignment_margin(matrix, assignment)
    if margin <= 0:
        raise ValueError("maximum-count one-to-one donor assignment is ambiguous")
    return matrix, assignment, margin


def _paired_repertoire_is_top_count(matrix: pd.DataFrame) -> pd.Series:
    """Mark plasma donors whose paired repertoire reaches the column maximum."""
    return pd.Series(
        np.diag(matrix.to_numpy()) == matrix.max(axis=0).to_numpy(),
        index=matrix.columns,
        name="paired_repertoire_is_top_count",
    )


def _matching_label_count(owner_by_detector: pd.Series) -> int:
    """Count plasma donors whose matched repertoire has the same label."""
    return sum(detector == owner for detector, owner in owner_by_detector.items())


def _draw_donor_matching(
    matrix: pd.DataFrame,
    assignment: pd.Series,
    *,
    n_label_matches: int,
    n_paired_top_count: int,
) -> Figure:
    fig, axm = create_figure(figsize=("0.4", "0.4"))
    ax = axm.next()
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", interpolation="nearest", aspect="equal", vmin=0)
    text_threshold = values.max() * 0.55

    for detector_index, detector in enumerate(matrix.columns):
        owner = assignment.loc[detector]
        owner_index = matrix.index.get_loc(owner)
        count = int(values[owner_index, detector_index])
        _outline_count_cell(
            ax,
            column=detector_index,
            row=owner_index,
            count=count,
            text_threshold=text_threshold,
        )

    ax.set_xticks(range(N_DONORS), DONOR_TICK_LABELS)
    ax.set_yticks(range(N_DONORS), DONOR_TICK_LABELS)
    ax.set_xlabel("Plasma donor")
    ax.set_ylabel("Repertoire donor")
    ax.tick_params(axis="both", length=0, pad=1)
    ax.set_title("Private IG repertoire matching", loc="left", fontsize=FONT_LARGE)
    ax.text(
        0,
        1.12,
        f"{n_label_matches}/{N_DONORS} labels recovered; {n_paired_top_count}/{N_DONORS} paired column maxima",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=IG_PRIVATE_COLOR,
        fontsize=FONT_SMALL,
    )
    ax.text(
        0,
        -0.14,
        "outline = maximum-count one-to-one assignment",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=IG_PRIVATE_COLOR,
        fontsize=FONT_SMALL,
    )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.025)
    colorbar.set_label("Private IG peptides detected once", fontsize=FONT_MEDIUM)
    colorbar.ax.tick_params(labelsize=FONT_SMALL, width=LINE_SMALL, length=2)
    return fig


@app.command("ig-repertoire-matching")
def ig_repertoire_matching(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Match the known plasma and repertoire rosters using private IG peptides.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    matrix, assignment, assignment_margin = _matched_roster(data_root)
    n_paired_top_count = int(_paired_repertoire_is_top_count(matrix).sum())
    n_label_matches = _matching_label_count(assignment)
    save_panel(
        _draw_donor_matching(
            matrix,
            assignment,
            n_label_matches=n_label_matches,
            n_paired_top_count=n_paired_top_count,
        ),
        out_dir,
        "plasma_private_ig_repertoire_matching",
    )

    logger.info(
        "Private IG donor matching: {}/{} global one-to-one assignments "
        "(score margin {}), {}/{} paired repertoires reach their plasma column maximum",
        n_label_matches,
        N_DONORS,
        assignment_margin,
        n_paired_top_count,
        N_DONORS,
    )


def _donor_score_ladder(matrix: pd.DataFrame, assignment: pd.Series) -> pd.DataFrame:
    """Expand the donor score matrix into plotting rows with match semantics."""
    expected_labels = list(DONORS)
    if assignment.index.tolist() != expected_labels or set(assignment) != set(DONORS):
        raise ValueError("donor score assignment must be a complete one-to-one roster")

    records: list[dict[str, object]] = []
    for plasma_donor in DONORS:
        scores = matrix[plasma_donor]
        paired_score = int(scores.loc[plasma_donor])
        maximum_score = int(scores.max())
        best_impostor_score = int(scores.drop(plasma_donor).max())
        paired_rank = 1 + int((scores > paired_score).sum())
        assigned_donor = assignment.loc[plasma_donor]
        for repertoire_donor, raw_score in zip(DONORS, scores.to_numpy(), strict=True):
            score = int(raw_score)
            records.append(
                {
                    "plasma_donor": plasma_donor,
                    "repertoire_donor": repertoire_donor,
                    "score": score,
                    "paired_rank": paired_rank,
                    "is_paired": repertoire_donor == plasma_donor,
                    "is_maximum": score == maximum_score,
                    "is_best_impostor": repertoire_donor != plasma_donor and score == best_impostor_score,
                    "is_global_assignment": repertoire_donor == assigned_donor,
                }
            )

    ladder = pd.DataFrame.from_records(records)
    score_groups = ladder.groupby(["plasma_donor", "score"], sort=False)["repertoire_donor"]
    score_multiplicity = score_groups.transform("size")
    score_position = score_groups.cumcount()
    score_denominator = (score_multiplicity - 1).clip(lower=1)
    score_offset = 0.28 * (score_position - (score_multiplicity - 1) / 2) / score_denominator
    ladder["plot_y"] = ladder["plasma_donor"].map({donor: index for index, donor in enumerate(DONORS)}) + score_offset

    assert len(ladder) == N_DONORS * N_DONORS
    assert int(ladder["is_paired"].sum()) == N_DONORS
    return ladder


def _draw_donor_score_ladders(
    ladder: pd.DataFrame,
    *,
    assignment_margin: int,
    n_paired_top_count: int,
    n_label_matches: int,
) -> Figure:
    """Draw all repertoire scores for each plasma donor with match markers."""
    paired = ladder[ladder["is_paired"]].set_index("plasma_donor").reindex(DONORS)
    maximum = ladder[ladder["is_maximum"]]
    selected = ladder[ladder["is_global_assignment"]]
    maxima_per_plasma = maximum.groupby("plasma_donor").size().reindex(DONORS)
    n_paired_unique_maximum = int((paired["is_maximum"] & maxima_per_plasma.eq(1)).sum())
    selected_score = int(selected["score"].sum())

    fig, axm = create_figure(figsize=("single", "0.5"))
    ax = axm.next()
    ax.scatter(
        ladder["score"],
        ladder["plot_y"],
        s=plot_settings.marker_sizes["small"],
        color=OWNER_ABSENT_COLOR,
        linewidths=0,
        label="all scores (ties offset)",
        zorder=1,
    )
    ax.scatter(
        maximum["score"],
        maximum["plot_y"],
        s=plot_settings.marker_sizes["large"],
        facecolors="none",
        edgecolors=TEXT_COLOR,
        linewidths=LINE_SMALL,
        label="maximum",
        zorder=2,
    )
    best_impostor = ladder[ladder["is_best_impostor"]]
    ax.scatter(
        best_impostor["score"],
        best_impostor["plot_y"],
        s=plot_settings.marker_sizes["medium"],
        marker="^",
        color=IG_PUBLIC_COLOR,
        linewidths=0,
        label="best impostor",
        zorder=3,
    )
    ax.scatter(
        paired["score"],
        paired["plot_y"],
        s=plot_settings.marker_sizes["medium"],
        marker="D",
        color=IG_PRIVATE_COLOR,
        linewidths=0,
        label="paired repertoire",
        zorder=4,
    )
    ax.scatter(
        selected["score"],
        selected["plot_y"],
        s=plot_settings.marker_sizes["large"],
        marker="s",
        facecolors="none",
        edgecolors=TEXT_COLOR,
        linewidths=LINE_MEDIUM,
        label="global assignment",
        zorder=5,
    )

    rank_x = float(ladder["score"].max()) + 2
    for donor_index, donor in enumerate(DONORS):
        ax.text(
            rank_x,
            donor_index,
            f"r{int(paired.loc[donor, 'paired_rank'])}",
            ha="center",
            va="center",
            fontsize=FONT_SMALL,
        )
    ax.text(rank_x, -0.62, "rank", ha="center", va="bottom", color=TEXT_COLOR, fontsize=FONT_SMALL)

    ax.set_yticks(range(N_DONORS), DONOR_TICK_LABELS)
    ax.set_ylim(N_DONORS - 0.5, -2.3)
    ax.set_xlim(-0.75, rank_x + 2)
    ax.set_xlabel("Private IG peptides detected once")
    ax.set_ylabel("Plasma donor")
    ax.set_title("Private IG donor score ladders", loc="left", fontsize=FONT_LARGE)
    ax.text(
        0,
        0.98,
        f"{n_paired_unique_maximum}/{N_DONORS} paired unique max; "
        f"{n_paired_top_count}/{N_DONORS} paired co-max\n"
        f"{n_label_matches}/{N_DONORS} labels recovered; "
        f"total {selected_score} vs {selected_score - assignment_margin}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=IG_PRIVATE_COLOR,
        fontsize=FONT_SMALL,
        linespacing=1.3,
    )
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)
    legend_handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="outside lower center",
        ncols=3,
        frameon=False,
        borderpad=0,
        borderaxespad=0.3,
        handletextpad=0.4,
        handleheight=1.0,
        columnspacing=0.8,
        fontsize=plot_settings.legend["font_size"],
    )
    return fig


@app.command("ig-donor-score-ladders")
def ig_donor_score_ladders(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Cohort figure-data directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render per-plasma private-IG repertoire score ladders.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.
    out_dir : Path
        Destination directory.
    """
    matrix, assignment, assignment_margin = _matched_roster(data_root)
    panel = _draw_donor_score_ladders(
        _donor_score_ladder(matrix, assignment),
        assignment_margin=assignment_margin,
        n_paired_top_count=int(_paired_repertoire_is_top_count(matrix).sum()),
        n_label_matches=_matching_label_count(assignment),
    )
    save_panel(panel, out_dir, "plasma_private_ig_donor_score_ladders")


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
    ax.set_xlabel("Detected in repertoire owner (%)")
    ax.set_ylabel("Repertoire donor")
    ax.set_title("Private IG peptides detected in one plasma donor", loc="left", fontsize=FONT_LARGE)
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)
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
    ax.set_xlabel("Plasma donors detecting\nprivate IG peptide", linespacing=1.3)
    ax.set_ylabel("Private IG peptides")
    ax.set_title("Detection multiplicity", loc="left", fontsize=FONT_LARGE)
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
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


if __name__ == "__main__":
    app()
