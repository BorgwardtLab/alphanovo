"""Render full-depth BCR validation controls as standalone Nature panels.

The panels retain two useful ideas from the earlier 50,000-read Plasma BCR
analysis, but recompute them from the finalized full-depth result tables. This
avoids carrying forward the earlier analysis's stale candidate counts.
"""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, set_panel_title, stylize
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.plasma_bcr_panels import PANEL_FORMATS
from experiments.plasma.panels.plasma_panel_data import DEFAULT_BCR_RESULTS_DIR, N_DONORS

mpl.use("Agg")

app = typer.Typer(add_completion=False)

FONT_SMALL = plot_settings.font_sizes["small"]
FONT_MEDIUM = plot_settings.font_sizes["medium"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
LINE_LARGE = plot_settings.linewidths["large"]
MATCH_SUMMARY_COLUMNS = (
    "individual",
    "n_candidate_peptides",
    "n_with_self_BCR_hit",
    "n_individual_specific_BCR_hit",
)


@dataclass(frozen=True)
class _ValidationStages:
    candidates: int
    own_repertoire: int
    own_only: int
    retained: int

    @property
    def counts(self) -> tuple[int, int, int, int]:
        return self.candidates, self.own_repertoire, self.own_only, self.retained


def _unique_il_peptides(path: Path) -> int:
    table = pd.read_csv(path, sep="\t", usecols=["peptide"])
    if table.empty:
        raise ValueError(f"{path} is empty")
    return int(table["peptide"].map(normalize_peptide_sequence).nunique())


def _load_match_summary(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "05_bcr_matches" / "peptide_match_summary.tsv"
    summary = pd.read_csv(path, sep="\t", usecols=list(MATCH_SUMMARY_COLUMNS))
    expected_individuals = set(range(1, N_DONORS + 1))
    if len(summary) != N_DONORS or set(summary["individual"]) != expected_individuals:
        raise ValueError(f"{path} must contain one row for each of {N_DONORS} donors")
    counts = summary.loc[:, MATCH_SUMMARY_COLUMNS[1:]]
    if not np.isfinite(counts.to_numpy(dtype=float)).all() or (counts < 0).any().any():
        raise ValueError(f"{path} contains invalid evidence counts")
    if (
        (summary["n_with_self_BCR_hit"] > summary["n_candidate_peptides"])
        | (summary["n_individual_specific_BCR_hit"] > summary["n_with_self_BCR_hit"])
    ).any():
        raise ValueError(f"{path} contains non-nested evidence counts")
    return summary


def _load_validation_stages(results_dir: Path) -> _ValidationStages:
    """Load the four nested full-depth BCR evidence stages."""
    summary = _load_match_summary(results_dir)
    stages = _ValidationStages(
        candidates=int(summary["n_candidate_peptides"].sum()),
        own_repertoire=int(summary["n_with_self_BCR_hit"].sum()),
        own_only=int(summary["n_individual_specific_BCR_hit"].sum()),
        retained=_unique_il_peptides(results_dir / "06_blast" / "retained.tsv"),
    )
    if any(later > earlier for earlier, later in pairwise(stages.counts)):
        raise ValueError(f"BCR evidence stages are not nested: {stages.counts}")
    return stages


def _load_depth_rarefaction(results_dir: Path) -> pd.DataFrame:
    """Load rarefaction totals and append the exact full-depth endpoint."""
    path = results_dir / "12_depth_rarefaction" / "rarefaction_by_depth.tsv"
    columns = (
        "depth_target",
        "mean_realized_records",
        "total_with_self_BCR_hit",
        "total_individual_specific_BCR_hit",
    )
    table = pd.read_csv(path, sep="\t", usecols=list(columns))
    if table.empty:
        raise ValueError(f"{path} is empty")
    if not np.isfinite(table.loc[:, columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains non-finite depths or peptide counts")
    if (table.loc[:, columns] <= 0).any().any():
        raise ValueError(f"{path} contains non-positive depths or peptide counts")
    if (table["depth_target"] == 50_000).sum() != 1:
        raise ValueError(f"{path} must contain one 50,000-read comparison")
    if (table["total_individual_specific_BCR_hit"] > table["total_with_self_BCR_hit"]).any():
        raise ValueError(f"{path} contains non-nested evidence counts")

    repertoire_path = results_dir / "05_bcr_matches" / "repertoire_summary.tsv"
    repertoire = pd.read_csv(repertoire_path, sep="\t", usecols=["individual", "n_productive"])
    expected_individuals = set(range(1, N_DONORS + 1))
    if len(repertoire) != N_DONORS or set(repertoire["individual"]) != expected_individuals:
        raise ValueError(f"{repertoire_path} must contain one row for each of {N_DONORS} donors")
    if (
        not np.isfinite(repertoire["n_productive"].to_numpy(dtype=float)).all()
        or (repertoire["n_productive"] <= 0).any()
    ):
        raise ValueError(f"{repertoire_path} contains invalid productive-record counts")

    summary = _load_match_summary(results_dir)
    full_depth = pd.DataFrame(
        [
            {
                "depth_target": int(repertoire["n_productive"].max()),
                "mean_realized_records": float(repertoire["n_productive"].mean()),
                "total_with_self_BCR_hit": int(summary["n_with_self_BCR_hit"].sum()),
                "total_individual_specific_BCR_hit": int(summary["n_individual_specific_BCR_hit"].sum()),
            }
        ],
        columns=columns,
    )
    table = pd.concat([table, full_depth], ignore_index=True)
    if table["mean_realized_records"].duplicated().any():
        raise ValueError(f"{path} repeats realized BCR depths")
    return table.sort_values("mean_realized_records").reset_index(drop=True)


def _compact_count(value: float, _position: int | None = None) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}m"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def _draw_validation_funnel(stages: _ValidationStages) -> Figure:
    """Draw what share of donor-peptide pairs each filter step keeps.

    Absolute counts on a log axis hid the one step that matters: cross-donor uniqueness
    discards 98.8% of the repertoire matches because framework sequence is germline and
    therefore shared. Plotting the retained share puts that step in front of the reader.
    """
    labels = ("All non-reference", "In own repertoire", "Absent from 17 others", "Length ≥ 9 aa")
    counts = stages.counts
    kept_share = [100.0, *(100.0 * current / previous for previous, current in pairwise(counts))]
    label_x = 104.0
    y_positions = np.arange(len(counts))
    fig, axm = create_figure(figsize=("single", "0.25"))
    ax = axm.next()
    ax.barh(y_positions, 100.0, height=0.62, color=GRID_COLOR, linewidth=0, zorder=1)
    ax.barh(y_positions, kept_share, height=0.62, color=IG_PRIVATE_COLOR, linewidth=0, zorder=2)
    for index, (y_position, count, share) in enumerate(zip(y_positions, counts, kept_share, strict=True)):
        ax.text(
            label_x,
            y_position - 0.16,
            f"{count:,}",
            ha="left",
            va="center",
            fontsize=FONT_MEDIUM,
            fontweight="bold",
            color=TEXT_COLOR,
        )
        note = "all candidates" if index == 0 else f"−{counts[index - 1] - count:,} ({100 - share:.1f}%)"  # noqa: RUF001
        ax.text(
            label_x,
            y_position + 0.21,
            note,
            ha="left",
            va="center",
            fontsize=FONT_SMALL,
            color=MUTED_TEXT_COLOR,
        )
    # The count column is drawn in data coordinates, which constrained layout cannot see, so
    # the axis reserves the right margin the widest removed-count note measures at this width.
    ax.set_xlim(0, 138)
    ax.set_ylim(len(counts) - 0.5, -0.5)
    ax.set_xticks((0, 50, 100), ("0", "50", "100%"))
    ax.set_yticks(y_positions, labels)
    ax.set_xlabel("Pairs kept from the stage above", fontsize=X_LABEL_SIZE)
    # A right-aligned subtitle collided with the left title at this canvas width; the
    # cross-donor loss it stated is already the third stage's removed-count note.
    set_panel_title(fig, ax, "BCR evidence filter", fontsize=TITLE_SIZE)
    ax.grid(axis="x", color=GRID_COLOR)
    ax.set_axisbelow(True)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


def _draw_depth_rarefaction(table: pd.DataFrame) -> Figure:
    x = table["mean_realized_records"].to_numpy(dtype=float)
    own_hits = table["total_with_self_BCR_hit"].to_numpy(dtype=float)
    own_only = table["total_individual_specific_BCR_hit"].to_numpy(dtype=float)
    comparison_depth = float(table.loc[table["depth_target"] == 50_000, "mean_realized_records"].iloc[0])

    fig, axm = create_figure(figsize=("single", "0.25"))
    own_axis = axm.next()
    specific_axis = own_axis.twinx()
    own_axis.plot(x, own_hits, color=IG_PUBLIC_COLOR, linewidth=LINE_LARGE, marker="o", markersize=2.5)
    specific_axis.plot(x, own_only, color=IG_PRIVATE_COLOR, linewidth=LINE_LARGE, marker="o", markersize=2.5)
    own_axis.axvline(comparison_depth, color=MUTED_TEXT_COLOR, linewidth=LINE_MEDIUM, linestyle="--")
    own_axis.text(
        comparison_depth,
        0.03,
        "50k subsample",
        transform=own_axis.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
    )
    own_axis.text(
        x[-1] * 1.08,
        own_hits[-1],
        f"{int(own_hits[-1]):,}",
        ha="left",
        va="center",
        fontsize=FONT_MEDIUM,
        color=IG_PUBLIC_COLOR,
    )
    specific_axis.text(
        x[-1] * 1.08,
        own_only[-1],
        f"{int(own_only[-1]):,}",
        ha="left",
        va="center",
        fontsize=FONT_MEDIUM,
        color=IG_PRIVATE_COLOR,
    )
    own_axis.set_xscale("log")
    own_axis.set_xlim(x[0] / 1.3, x[-1] * 3.0)
    own_axis.set_ylim(0, own_hits.max() * 1.15)
    specific_axis.set_ylim(0, own_only.max() * 1.15)
    own_axis.set_xlabel("Mean BCR records per donor", fontsize=X_LABEL_SIZE)
    own_axis.set_ylabel("Own-repertoire hits", color=IG_PUBLIC_COLOR, fontsize=Y_LABEL_SIZE)
    specific_axis.set_ylabel("Own-repertoire-only hits", color=IG_PRIVATE_COLOR, fontsize=Y_LABEL_SIZE)
    set_panel_title(fig, own_axis, "BCR depth tightens specificity", fontsize=TITLE_SIZE)
    own_axis.xaxis.set_major_formatter(FuncFormatter(_compact_count))
    own_axis.yaxis.set_major_formatter(FuncFormatter(_compact_count))
    specific_axis.yaxis.set_major_formatter(FuncFormatter(_compact_count))
    own_axis.tick_params(axis="y", colors=IG_PUBLIC_COLOR)
    specific_axis.tick_params(axis="y", colors=IG_PRIVATE_COLOR, labelsize=TICK_LABEL_SIZE)
    own_axis.grid(axis="both", color=GRID_COLOR)
    stylize(own_axis)
    own_axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    specific_axis.spines["top"].set_visible(False)
    specific_axis.spines["left"].set_visible(False)
    specific_axis.spines["right"].set_color(IG_PRIVATE_COLOR)
    specific_axis.tick_params(axis="x", bottom=False, labelbottom=False)
    return fig


@app.command()
def run(
    results_dir: Path = typer.Option(DEFAULT_BCR_RESULTS_DIR, help="Canonical DIA-confirmed BCR result directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render full-depth BCR filtering and depth-control panels.

    Parameters
    ----------
    results_dir : pathlib.Path
        DIA-confirmed, mass-equivalent Plasma BCR result directory.
    out_dir : pathlib.Path
        Writable output directory.
    """
    stages = _load_validation_stages(results_dir)
    depth = _load_depth_rarefaction(results_dir)
    save_panel(
        _draw_validation_funnel(stages),
        out_dir,
        "plasma_bcr_validation_funnel",
        formats=PANEL_FORMATS,
    )
    save_panel(
        _draw_depth_rarefaction(depth),
        out_dir,
        "plasma_bcr_depth_specificity",
        formats=PANEL_FORMATS,
    )
    logger.info(
        "BCR filtering {:,} -> {:,} -> {:,} -> {:,}; full-depth own-only candidates {:,}",
        *stages.counts,
        int(depth["total_individual_specific_BCR_hit"].iloc[-1]),
    )


if __name__ == "__main__":
    app()
