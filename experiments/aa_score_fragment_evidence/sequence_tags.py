"""Sequence tags: runs of consecutive residues that a per-residue score keeps.

Masking the residues of a candidate whose score falls below a threshold leaves runs of consecutive residues; runs of
at least a minimum length are tags. A tag is right when all its residues are right. The head and the decoder are
compared at the same yield, the fraction of residues that end up in tags, rather than at the same threshold.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.prediction_speclib_writer import CANDIDATE_IDENTITY
from experiments.aa_score_fragment_evidence.figure_helpers import FULL_WIDTH_IN, SCORE_COLORS, SCORES, save

CANDIDATE_KEYS = ["spectra", *CANDIDATE_IDENTITY]
TAG_LENGTHS_MIN = {3: "-", 5: "--"}
THRESHOLDS = 60


def tag_runs(candidate: np.ndarray, kept: np.ndarray, right: np.ndarray) -> pd.DataFrame:
    """Runs of kept consecutive residues.

    Parameters
    ----------
    candidate : np.ndarray
        Candidate of every residue, with the residues of a candidate adjacent and in order.
    kept : np.ndarray
        Whether every residue is kept.
    right : np.ndarray
        Whether every residue is right.

    Returns
    -------
    pd.DataFrame
        One row per run: its ``candidate``, ``length`` and whether all its residues are ``right``.
    """
    previous_kept = np.concatenate(([False], kept[:-1]))
    previous_candidate = np.concatenate(([-1], candidate[:-1]))
    starts = kept & (~previous_kept | (candidate != previous_candidate))
    run = np.cumsum(starts) - 1
    length = np.bincount(run[kept], minlength=int(starts.sum()))
    right_count = np.bincount(run[kept], weights=right[kept].astype(float), minlength=int(starts.sum()))
    return pd.DataFrame({"candidate": candidate[starts], "length": length, "right": right_count == length})


def tag_yield(residues: pd.DataFrame, score: str, thresholds: np.ndarray, length_min: int) -> pd.DataFrame:
    """Tags of every threshold: their precision, the fraction of residues they hold and the candidates they serve.

    Parameters
    ----------
    residues : pd.DataFrame
        Labelled residues of one candidate per spectrum with ``CANDIDATE_KEYS``, ``residue_index``,
        ``residue_correct``, ``candidate_correct`` and ``score``.

    Returns
    -------
    pd.DataFrame
        Per threshold: ``tags``, ``precision`` (fraction of right tags), ``residues_in_tags`` (fraction of all
        residues), ``mean_length``, and for wrong candidates ``wrong_with_right_tag`` and ``wrong_with_wrong_tag``.
    """
    ordered = residues.sort_values([*CANDIDATE_KEYS, "residue_index"], kind="stable")
    candidate = ordered.groupby(CANDIDATE_KEYS, sort=False).ngroup().to_numpy()
    right = ordered["residue_correct"].astype(bool).to_numpy()
    wrong_candidate = ~ordered.groupby(CANDIDATE_KEYS, sort=False)["candidate_correct"].first().astype(bool).to_numpy()
    values = ordered[score].to_numpy()
    rows = []
    for threshold in thresholds:
        runs = tag_runs(candidate, values >= threshold, right)
        tags = runs[runs["length"] >= length_min]
        in_wrong = wrong_candidate[tags["candidate"].to_numpy()]
        rows.append(
            {
                "threshold": threshold,
                "tags": len(tags),
                "precision": tags["right"].mean() if len(tags) else np.nan,
                "residues_in_tags": tags["length"].sum() / len(ordered),
                "mean_length": tags["length"].mean() if len(tags) else np.nan,
                "wrong_with_right_tag": tags.loc[in_wrong & tags["right"].to_numpy(), "candidate"].nunique()
                / wrong_candidate.sum(),
                "wrong_with_wrong_tag": tags.loc[in_wrong & ~tags["right"].to_numpy(), "candidate"].nunique()
                / wrong_candidate.sum(),
            }
        )
    return pd.DataFrame(rows)


def plot_sequence_tags(residues: pd.DataFrame, figure_dir: Path) -> None:
    """Tag precision and the wrong candidates that keep a right tag, against the fraction of residues in tags."""
    labelled = residues[(residues["beam_rank"] == 0) & residues["residue_correct"].notna()]
    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN, 2.3))
    tables = []
    for column, label in SCORES.items():
        thresholds = np.unique(np.quantile(labelled[column], np.linspace(0.0, 0.99, THRESHOLDS)))
        for length_min, style in TAG_LENGTHS_MIN.items():
            table = tag_yield(labelled, column, thresholds, length_min).assign(score=column, length_min=length_min)
            tables.append(table)
            name = f"{label}, {length_min}+ residues"
            options = {"color": SCORE_COLORS[column], "linestyle": style, "label": name}
            axes[0, 0].plot(table["residues_in_tags"], table["precision"], **options)
            axes[0, 1].plot(table["residues_in_tags"], table["wrong_with_right_tag"], **options)
            axes[0, 2].plot(table["residues_in_tags"], table["wrong_with_wrong_tag"], **options)
    labels = ("right tags", "wrong candidates with a right tag", "wrong candidates with a wrong tag")
    for ax, ylabel in zip((axes[0, 0], axes[0, 1], axes[0, 2]), labels, strict=True):
        ax.set_xlabel("residues in tags")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 1)
        stylize(ax)
    axes[0, 0].legend(frameon=False, fontsize=4.5)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(figure_dir / "sequence_tags.csv", index=False)
    logger.info(
        "Sequence tags: {:,} labelled first candidates, {:.1%} wrong.",
        labelled.groupby(CANDIDATE_KEYS).ngroups,
        1 - labelled.groupby(CANDIDATE_KEYS)["candidate_correct"].first().astype(bool).mean(),
    )
    save(fig, figure_dir, "sequence_tags")
