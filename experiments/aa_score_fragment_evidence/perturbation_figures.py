"""Figures of the perturbation experiments: candidate edits, spectrum edits, peak scaling and ion series.

``candidate_edits``
    Change of the scores around swaps and isobaric substitutions of right candidates, how often the lowest score of
    an edited candidate falls on an edited residue, split by the evidence at the sites that tell the edit apart, and
    the candidate's calibrated score with the decoded and the recomputed decode score.
``phospho_moves``
    Change of the scores at the two residues of a phosphate move, against the covered sites between them.
``swap_evidence``
    Scores of the decoded and the swapped order at the swapped residues on the spectrum as measured, with the ions
    of the swapped order added, moved there, or with as many peaks added at random.
``peak_scaling``
    Change of the head score next to a site whose peaks are scaled, against the factor, with matched controls.
``ion_series``
    Change of the head score next to a site when its b ions, its y ions or both are removed, for sites with both.

The tables come from ``candidate_edits.py`` and ``peak_ablation.py``; the site coverage of the decoded candidates
comes from the residue table.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes

from alphanovo.utils.figures.colors import BLUE, INK, MUTED, ORANGE, RED, TEAL
from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.prediction_speclib_writer import SPECTRUM_IDENTITY
from experiments.aa_score_fragment_evidence.figure_helpers import (
    FULL_WIDTH_IN,
    SCORE_COLORS,
    SCORES,
    Ions,
    draw_mean_line,
    mean_intervals,
    save,
    site_columns,
)

EDIT_KEYS = ["spectra", *SPECTRUM_IDENTITY, "kind", "edit_start", "edit_stop", "detail"]
EDIT_COLORS = {"swap": BLUE, "isobaric": ORANGE, "phospho": RED}
SPECTRUM_EDITS = ("none", "swap_peaks", "flip", "random_peaks")
OFFSET_MAX = 4
SERIES = ("b", "y", "by", "all")
SERIES_COLORS = {"b": BLUE, "y": ORANGE, "by": RED, "all": INK}
DELTAS = {"aa_score": "aa_score_baseline", "decoder_probability": "decoder_probability_baseline"}


def edit_offset(edits: pd.DataFrame) -> np.ndarray:
    """Offset of a residue of the decoded candidate from the edited block: 0 inside, negative before, positive after."""
    index, start, stop = (edits[column].to_numpy() for column in ("original_residue_index", "edit_start", "edit_stop"))
    return np.where(index < start, index - start, np.where(index > stop, index - stop, 0))


def determining_sites(edits: pd.DataFrame, first: pd.DataFrame, site_column: str) -> pd.DataFrame:
    """Sites of the decoded candidate inside every edited block, and how many of them are covered.

    The sites between ``edit_start`` and ``edit_stop`` are the only sites of the decoded candidate whose fragments
    differ from the edited candidate's: the site between swapped residues, the sites between the two positions of a
    phosphate, and the site inside a residue pair that becomes one residue. A residue that becomes a pair has none.

    Returns
    -------
    pd.DataFrame
        ``EDIT_KEYS``, ``sites`` and ``covered``.
    """
    blocks = edits.loc[edits["kind"] != "none", EDIT_KEYS].drop_duplicates()
    blocks["site"] = [
        list(range(start, stop)) for start, stop in zip(blocks["edit_start"], blocks["edit_stop"], strict=True)
    ]
    sites = blocks.explode("site").dropna(subset="site").astype({"site": np.int64})
    coverage = first[["spectra", *SPECTRUM_IDENTITY, "residue_index", site_column]].rename(
        columns={"residue_index": "site"}
    )
    sites = sites.merge(coverage, on=["spectra", *SPECTRUM_IDENTITY, "site"], how="left", validate="many_to_one")
    covered = sites.assign(covered=sites[site_column] > 0).groupby(EDIT_KEYS)["covered"].agg(covered="sum")
    blocks = blocks.drop(columns="site").merge(covered, on=EDIT_KEYS, how="left")
    blocks["sites"] = blocks["edit_stop"] - blocks["edit_start"]
    blocks["covered"] = blocks["covered"].fillna(0).astype(int)
    return blocks


def evidence_class(blocks: pd.DataFrame) -> pd.Series:
    """``covered`` when a determining site is covered, ``uncovered`` when none is, ``no site`` without one."""
    return pd.Series(
        np.where(blocks["sites"] == 0, "no site", np.where(blocks["covered"] > 0, "covered", "uncovered")),
        index=blocks.index,
    )


def lowest_on_edited(edits: pd.DataFrame) -> pd.DataFrame:
    """Per edited candidate: whether its lowest head and decoder scores fall on edited residues; the edited share."""
    grouped = edits.groupby(EDIT_KEYS, sort=False)
    table = grouped["edited"].agg(random="mean")
    for column in SCORES:
        table[column] = edits.loc[grouped[column].idxmin(), "edited"].to_numpy()
    table["edit_in_list"] = grouped["edit_in_list"].first() > 0
    return table.reset_index()


def draw_edit_profile(ax: Axes, edited: pd.DataFrame) -> pd.DataFrame:
    """Mean change of the head and decoder scores against the offset from swaps and isobaric substitutions."""
    near = edited[edited["kind"].isin(["swap", "isobaric"]) & (edited["offset"].abs() <= OFFSET_MAX)]
    tables = []
    for column, baseline in DELTAS.items():
        frame = near.assign(delta=near[column] - near[baseline])
        profile = mean_intervals(frame, ["kind", "offset"], "delta")
        for kind in ("swap", "isobaric"):
            linestyle = "-" if column == "aa_score" else "--"
            draw_mean_line(ax, profile.loc[kind], EDIT_COLORS[kind], f"{kind}, {SCORES[column]}", linestyle=linestyle)
        tables.append(profile.assign(value=column))
    ax.axhline(0, color=MUTED, linewidth=0.5)
    ax.set_xlabel("residues from the edit")
    ax.set_ylabel("score change")
    ax.legend(loc="lower right", frameon=False, fontsize=4.5)
    stylize(ax)
    return pd.concat(tables)


def draw_localisation(ax: Axes, localisation: pd.DataFrame, title: str) -> None:
    """Share of edited candidates whose lowest score falls on an edited residue, by kind and evidence."""
    table = localisation.groupby(["kind", "evidence"])[[*SCORES, "random"]].mean()
    positions = np.arange(len(table))
    colors = [*(SCORE_COLORS[column] for column in SCORES), INK]
    labels = [*SCORES.values(), "random residue"]
    for offset, column, color, label in zip((-0.25, 0.0, 0.25), [*SCORES, "random"], colors, labels, strict=True):
        ax.bar(positions + offset, table[column], width=0.25, color=color, label=label)
    ax.set_xticks(positions, [f"{kind}, {evidence}" for kind, evidence in table.index], rotation=45, ha="right")
    ax.set_ylabel("lowest score on an edited residue")
    ax.set_ylim(0, 1.35)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_title(title, fontsize=6)
    ax.legend(loc="upper left", frameon=False, fontsize=4.5)
    stylize(ax)


def candidate_scores(edits: pd.DataFrame) -> pd.DataFrame:
    """Calibrated score of every decoded candidate and its edits, with the decoded and the recomputed decode score."""
    passes = edits.drop_duplicates([*EDIT_KEYS, "candidate", "spectrum_edit"])
    decoded = passes.loc[passes["kind"] == "none", ["spectra", *SPECTRUM_IDENTITY, "calibrated_score"]]
    edited = passes[(passes["candidate"] == "edited") & (passes["spectrum_edit"] == "none")]
    edited = edited.merge(
        decoded.rename(columns={"calibrated_score": "calibrated_score_decoded"}), on=["spectra", *SPECTRUM_IDENTITY]
    )
    return edited[
        [*EDIT_KEYS, "edit_in_list", "calibrated_score_decoded", "calibrated_score", "calibrated_score_rescored"]
    ]


def draw_candidate_scores(ax: Axes, scores: pd.DataFrame) -> None:
    """Mean calibrated score of the decoded candidates and of their edits, by kind."""
    arms = {
        "calibrated_score_decoded": ("decoded candidate", INK),
        "calibrated_score": ("edited, decode score kept", TEAL),
        "calibrated_score_rescored": ("edited, decode score recomputed", MUTED),
    }
    kinds = [kind for kind in EDIT_COLORS if kind in set(scores["kind"])]
    positions = np.arange(len(kinds))
    for offset, (column, (label, color)) in zip((-0.25, 0.0, 0.25), arms.items(), strict=True):
        table = mean_intervals(scores, "kind", column).reindex(kinds)
        ax.bar(positions + offset, table["mean"], width=0.25, color=color, label=label)
    ax.set_xticks(positions, kinds)
    ax.set_ylabel("mean calibrated score")
    ax.set_ylim(0, 1.35)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="upper left", frameon=False, fontsize=4.5)
    stylize(ax)


def plot_candidate_edits(edits: pd.DataFrame, first: pd.DataFrame, ions: Ions, figure_dir: Path) -> None:
    """Score changes, localisation and candidate scores of swaps, isobaric substitutions and phosphate moves."""
    blocks = determining_sites(edits, first, site_columns(ions)[1])
    blocks["evidence"] = evidence_class(blocks)
    edited = edits[(edits["candidate"] == "edited") & (edits["spectrum_edit"] == "none")]
    edited = edited.assign(offset=edit_offset(edited))
    localisation = lowest_on_edited(edited).merge(blocks[[*EDIT_KEYS, "evidence"]], on=EDIT_KEYS)
    scores = candidate_scores(edits)

    fig, axes = create_figure(1, 4, figsize=(FULL_WIDTH_IN, 2.4))
    profile = draw_edit_profile(axes[0, 0], edited)
    draw_localisation(axes[0, 1], localisation[~localisation["edit_in_list"]], "edit not in the list")
    draw_localisation(axes[0, 2], localisation[localisation["edit_in_list"]], "edit in the list")
    draw_candidate_scores(axes[0, 3], scores)
    profile.to_csv(figure_dir / "candidate_edit_profile.csv")
    summary = localisation.groupby(["kind", "evidence", "edit_in_list"])[[*SCORES, "random"]].agg(["mean", "size"])
    summary.to_csv(figure_dir / "candidate_edit_localisation.csv")
    scores.groupby("kind")[["calibrated_score_decoded", "calibrated_score", "calibrated_score_rescored"]].mean().to_csv(
        figure_dir / "candidate_edit_scores.csv"
    )
    logger.info("Lowest score on an edited residue:\n{}", summary)
    save(fig, figure_dir, "candidate_edits")


def plot_phospho_moves(edits: pd.DataFrame, first: pd.DataFrame, ions: Ions, figure_dir: Path) -> None:
    """Score change at the two residues of a phosphate move against the covered sites between them."""
    blocks = determining_sites(edits, first, site_columns(ions)[1])
    moves = edits[(edits["kind"] == "phospho") & (edits["candidate"] == "edited") & edits["edited"]]
    if moves.empty:
        logger.info("No phosphate moves; skipping the figure.")
        return
    moves = moves.merge(blocks[[*EDIT_KEYS, "covered"]], on=EDIT_KEYS)
    moves["covered_sites"] = np.minimum(moves["covered"], 3)
    scores = candidate_scores(edits)
    scores = scores[scores["kind"] == "phospho"].merge(blocks[[*EDIT_KEYS, "covered"]], on=EDIT_KEYS)
    scores["covered_sites"] = np.minimum(scores["covered"], 3)
    scores["decoded_preferred"] = scores["calibrated_score_decoded"] > scores["calibrated_score_rescored"]

    fig, axes = create_figure(1, 2, figsize=(FULL_WIDTH_IN / 2, 2.2))
    ax = axes[0, 0]
    tables = []
    for column, baseline in DELTAS.items():
        table = mean_intervals(moves.assign(delta=moves[column] - moves[baseline]), "covered_sites", "delta")
        draw_mean_line(ax, table, SCORE_COLORS[column], SCORES[column])
        tables.append(table.assign(value=column))
    ax.axhline(0, color=MUTED, linewidth=0.5)
    ax.set_xticks([0, 1, 2, 3], ["0", "1", "2", "3+"])
    ax.set_xlabel("covered sites between the two positions")
    ax.set_ylabel("score change at the two residues")
    ax.legend(frameon=False, fontsize=4.5)
    stylize(ax)
    ax = axes[0, 1]
    preferred = mean_intervals(
        scores.assign(preferred=scores["decoded_preferred"].astype(float)), "covered_sites", "preferred"
    )
    draw_mean_line(ax, preferred, TEAL, "decoded position scores higher")
    ax.set_xticks([0, 1, 2, 3], ["0", "1", "2", "3+"])
    ax.set_xlabel("covered sites between the two positions")
    ax.set_ylabel("decoded position preferred")
    ax.set_ylim(0, 1)
    stylize(ax)
    pd.concat([*tables, preferred.assign(value="decoded_preferred")]).to_csv(figure_dir / "phospho_moves.csv")
    save(fig, figure_dir, "phospho_moves")


def swap_block_scores(edits: pd.DataFrame) -> pd.DataFrame:
    """Mean head and decoder score at the swapped residues for every swap, candidate order and spectrum edit.

    Swaps keep positions, so the decoded order on the unedited spectrum is read from the baseline columns of the
    swapped candidate's rows.
    """
    swaps = edits[(edits["kind"] == "swap")]
    swaps = swaps[swaps["original_residue_index"].between(swaps["edit_start"], swaps["edit_stop"])]
    keys = [*EDIT_KEYS, "candidate", "spectrum_edit"]
    scored = swaps.groupby(keys)[[*SCORES, "calibrated_score_rescored"]].mean().reset_index()
    unedited = swaps[(swaps["candidate"] == "edited") & (swaps["spectrum_edit"] == "none")]
    decoded = unedited.groupby(EDIT_KEYS)[list(DELTAS.values())].mean().reset_index()
    decoded = decoded.rename(columns={baseline: column for column, baseline in DELTAS.items()})
    passes = edits.drop_duplicates(["spectra", *SPECTRUM_IDENTITY, "kind"])
    decoded = decoded.merge(
        passes.loc[passes["kind"] == "none", ["spectra", *SPECTRUM_IDENTITY, "calibrated_score_rescored"]],
        on=["spectra", *SPECTRUM_IDENTITY],
    ).assign(candidate="original", spectrum_edit="none")
    table = pd.concat([scored, decoded], ignore_index=True)
    with_peaks = set(map(tuple, table.loc[table["spectrum_edit"] == "flip", EDIT_KEYS].to_numpy()))
    return table[[tuple(key) in with_peaks for key in table[EDIT_KEYS].to_numpy()]]


def plot_swap_evidence(edits: pd.DataFrame, figure_dir: Path) -> None:
    """Scores of the decoded and the swapped order at the swapped residues under every spectrum edit."""
    table = swap_block_scores(edits)
    wide = table.pivot_table(
        index=EDIT_KEYS, columns=["candidate", "spectrum_edit"], values=[*SCORES, "calibrated_score_rescored"]
    )
    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN * 3 / 4, 2.2))
    positions = np.arange(len(SPECTRUM_EDITS))
    for ax, column in zip((axes[0, 0], axes[0, 1]), SCORES, strict=True):
        for offset, candidate, color in ((-0.2, "original", INK), (0.2, "edited", RED)):
            means = [wide[(column, candidate, edit)].mean() for edit in SPECTRUM_EDITS]
            label = "decoded order" if candidate == "original" else "swapped order"
            ax.bar(positions + offset, means, width=0.4, color=color, label=label)
        ax.set_xticks(positions, SPECTRUM_EDITS, rotation=30)
        ax.set_ylabel(f"{SCORES[column]} at the swap")
        ax.set_ylim(0, 1.35)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.legend(loc="upper left", frameon=False, fontsize=4.5)
        stylize(ax)
    ax = axes[0, 2]
    rows = []
    for column, label, color in (
        ("aa_score", "head score at the swap", SCORE_COLORS["aa_score"]),
        ("decoder_probability", "decoder probability at the swap", SCORE_COLORS["decoder_probability"]),
        ("calibrated_score_rescored", "calibrated score", INK),
    ):
        rates = [(wide[(column, "edited", edit)] > wide[(column, "original", edit)]).mean() for edit in SPECTRUM_EDITS]
        ax.plot(positions, rates, marker="o", markersize=2, color=color, label=label)
        rows.append(pd.Series(rates, index=SPECTRUM_EDITS, name=column))
    ax.set_xticks(positions, SPECTRUM_EDITS, rotation=30)
    ax.set_ylabel("swapped order preferred")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=4.5)
    stylize(ax)
    preference = pd.DataFrame(rows)
    preference.to_csv(figure_dir / "swap_evidence_preference.csv")
    table.groupby(["candidate", "spectrum_edit"])[[*SCORES, "calibrated_score_rescored"]].mean().to_csv(
        figure_dir / "swap_evidence.csv"
    )
    logger.info("Swaps with spectrum edits: {:,}; swapped order preferred:\n{}", len(wide), preference)
    save(fig, figure_dir, "swap_evidence")


def flanking(ablation: pd.DataFrame) -> pd.DataFrame:
    """Rows of the two residues next to an edited site."""
    return ablation[(ablation["kind"] != "baseline") & (ablation["offset"].abs() == 1)]


def plot_peak_scaling(ablation: pd.DataFrame, figure_dir: Path) -> None:
    """Head score change next to a site against the factor its peaks' model input intensities are scaled by."""
    rows = flanking(ablation[ablation["ions"] == "all"])
    table = mean_intervals(rows, ["kind", "factor"], "delta")
    fig, axes = create_figure(1, 1, figsize=(FULL_WIDTH_IN / 3, 2.2))
    ax = axes[0, 0]
    factors = sorted(set(rows["factor"]))
    for kind, color, label in (("site", RED, "peaks of the site"), ("control", MUTED, "as many unmatched peaks")):
        series = table.loc[kind].reindex(factors)
        series.index = np.arange(len(factors))
        draw_mean_line(ax, series, color, label)
    ax.axhline(0, color=MUTED, linewidth=0.5)
    ax.set_xticks(np.arange(len(factors)), [f"{factor:g}" for factor in factors])
    ax.set_xlabel("intensity factor")
    ax.set_ylabel("head score change next to the site")
    ax.legend(frameon=False, fontsize=4.5)
    stylize(ax)
    table.to_csv(figure_dir / "peak_scaling.csv")
    save(fig, figure_dir, "peak_scaling")


def series_deltas(ablation: pd.DataFrame) -> pd.DataFrame:
    """Head score change of the residues next to sites with b and y ions, one column per removed ion series."""
    removed = ablation[(ablation["factor"] == 0) & (ablation["kind"] != "baseline") & (ablation["offset"].abs() <= 2)]
    keys = ["spectra", *SPECTRUM_IDENTITY, "kind", "site", "residue_index", "offset"]
    wide = removed.pivot_table(index=keys, columns="ions", values="delta").dropna(subset=list(SERIES))
    return wide.assign(interaction=wide["by"] - wide["b"] - wide["y"]).reset_index()


def plot_ion_series(ablation: pd.DataFrame, figure_dir: Path) -> None:
    """Head score change next to sites with both series when b, y, both or all ions of the site are removed."""
    wide = series_deltas(ablation)
    long = wide.melt(
        id_vars=["kind", "offset"], value_vars=[*SERIES, "interaction"], var_name="ions", value_name="delta"
    )
    table = mean_intervals(long, ["kind", "ions", "offset"], "delta")
    fig, axes = create_figure(1, 2, figsize=(FULL_WIDTH_IN * 2 / 3, 2.2))
    offsets = sorted(set(wide["offset"]))
    for ax, kind in zip((axes[0, 0], axes[0, 1]), ("site", "control"), strict=True):
        for index, ions in enumerate(SERIES):
            series = table.loc[(kind, ions)].reindex(offsets)
            positions = np.arange(len(offsets)) + (index - 1.5) * 0.18
            ax.bar(positions, series["mean"], width=0.18, color=SERIES_COLORS[ions], label=ions)
        interaction = table.loc[(kind, "interaction")].reindex(offsets)
        ax.plot(np.arange(len(offsets)), interaction["mean"], "k_", markersize=8, label="by - b - y")
        ax.axhline(0, color=MUTED, linewidth=0.5)
        ax.set_xticks(np.arange(len(offsets)), [str(offset) for offset in offsets])
        ax.set_xlabel("residues from the site")
        ax.set_ylabel("head score change")
        ax.set_title("peaks of the site" if kind == "site" else "as many unmatched peaks", fontsize=6)
        ax.legend(frameon=False, fontsize=4.5, title="ions removed", title_fontsize=4.5)
        stylize(ax)
    table.to_csv(figure_dir / "ion_series.csv")
    logger.info("Ion series, sites with b and y ions: {:,} residue rows.", len(wide))
    save(fig, figure_dir, "ion_series")
