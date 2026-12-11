"""Where wrong first candidates differ from their references, and whether the head marks those residues.

A wrong candidate and its reference share prefix masses at some cleavage sites, the anchors. Between consecutive
anchors lies a block of candidate residues and a block of reference residues with the same mass. A block is a
``match`` when it holds one residue of the same mass on both sides, a ``swap`` when two residues trade places, a
``reordering`` when more residues are reordered, and a ``substitution`` when the residues differ but their masses
add up within the tolerance, such as N for GG or K for Q. Where the full masses do not anchor, shared suffix masses
anchor the residues after the last prefix anchor from the C-terminus, and the residues between the last prefix and
the first suffix anchor form an ``unanchored`` block. Terminal modifications, which are not residues of the tables,
count towards the terminal residues.

The internal sites of a block, between its residues, are the only sites whose fragments tell the candidate from the
reference. Their coverage on the reference side comes from ``reference_residues.py``.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.constants.modification import MOD_MASS
from loguru import logger
from matplotlib.axes import Axes

from alphanovo.utils.figures.colors import INK, MUTED, TEAL
from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.prediction_speclib_writer import SPECTRUM_IDENTITY
from experiments.aa_score_fragment_evidence.figure_helpers import (
    FULL_WIDTH_IN,
    SCORE_COLORS,
    SCORES,
    Ions,
    mean_intervals,
    save,
    site_columns,
)

BLOCK_TYPES = ("swap", "reordering", "substitution", "unanchored")
EVIDENCE = ("covered", "uncovered", "no internal site")
EVIDENCE_COLORS = dict(zip(EVIDENCE, (TEAL, INK, MUTED), strict=True))
KEYS = ["spectra", *SPECTRUM_IDENTITY]


def prefix_anchors(candidate: np.ndarray, reference: np.ndarray, tolerance: float) -> list[tuple[int, int]]:
    """Residue counts ``(i, j)`` after which the candidate's and the reference's prefix masses agree, from (0, 0)."""
    candidate_prefix = np.concatenate(([0.0], np.cumsum(candidate)))
    reference_prefix = np.concatenate(([0.0], np.cumsum(reference)))
    n, m = len(candidate), len(reference)
    anchors = [(0, 0)]
    i = j = 0
    while i < n or j < m:
        if j == m or (i < n and candidate_prefix[i + 1] <= reference_prefix[j + 1]):
            i += 1
        else:
            j += 1
        if abs(candidate_prefix[i] - reference_prefix[j]) <= tolerance:
            anchors.append((i, j))
    return anchors


def anchored_blocks(
    candidate: np.ndarray, reference: np.ndarray, tolerance: float
) -> tuple[list[tuple[int, int, int, int]], int | None]:
    """Blocks between the shared prefix and suffix masses of a candidate and its reference.

    Parameters
    ----------
    candidate, reference : np.ndarray
        Residue masses in N-to-C order.
    tolerance : float
        Largest difference of two prefix or suffix masses that anchor, in Da.

    Returns
    -------
    blocks : list[tuple[int, int, int, int]]
        Candidate residues ``[start, stop)`` and reference residues ``[start, stop)`` of every block, 0-based.
    unanchored : int | None
        Index of the block between the last prefix and the first suffix anchor when the full masses differ.
    """
    n, m = len(candidate), len(reference)
    anchors = prefix_anchors(candidate, reference, tolerance)
    unanchored = None
    if anchors[-1] != (n, m):
        i_last, j_last = anchors[-1]
        suffix = prefix_anchors(candidate[i_last:][::-1], reference[j_last:][::-1], tolerance)
        unanchored = len(anchors) - 1
        anchors += [(n - i, m - j) for i, j in reversed(suffix) if n - i > i_last and m - j > j_last]
    return [(i0, i1, j0, j1) for (i0, j0), (i1, j1) in pairwise(anchors)], unanchored


def block_type(candidate: np.ndarray, reference: np.ndarray, same_mass: float) -> str:
    """Kind of difference between the residue masses of an anchored candidate block and its reference block."""
    if len(candidate) == len(reference) == 1 and abs(candidate[0] - reference[0]) <= same_mass:
        return "match"
    if len(candidate) == len(reference) and np.allclose(np.sort(candidate), np.sort(reference), rtol=0, atol=same_mass):
        return "swap" if len(candidate) == 2 else "reordering"
    return "substitution"


def terminal_masses(mods: str, mod_sites: str) -> tuple[float, float]:
    """Masses of the N- and C-terminal modifications of an alphabase peptide, in Da."""
    n_terminal = c_terminal = 0.0
    if mods:
        for mod, site in zip(mods.split(";"), mod_sites.split(";"), strict=True):
            if site == "0":
                n_terminal += MOD_MASS[mod]
            elif site == "-1":
                c_terminal += MOD_MASS[mod]
    return n_terminal, c_terminal


def candidate_terminal_masses(output_dir: Path, names: list[str]) -> pd.DataFrame:
    """Terminal modification masses of the first candidates of every spectra name."""
    frames = []
    for name in names:
        candidates = pd.read_parquet(
            output_dir / name / "candidates.parquet",
            columns=[*SPECTRUM_IDENTITY, "mods", "mod_sites"],
            filters=[("beam_rank", "==", 0)],
        )
        masses = [
            terminal_masses(mods or "", str(sites))
            for mods, sites in candidates[["mods", "mod_sites"]].itertuples(index=False)
        ]
        frames.append(
            candidates[SPECTRUM_IDENTITY].assign(
                spectra=name,
                n_terminal_mass=[mass[0] for mass in masses],
                c_terminal_mass=[mass[1] for mass in masses],
            )
        )
    return pd.concat(frames, ignore_index=True)


def residue_mass_array(residues: pd.DataFrame, masses: dict[str, float]) -> np.ndarray:
    """Residue masses of one peptide with its terminal modifications on its terminal residues."""
    values = residues["residue"].map(masses).to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"No mass for residues {sorted(set(residues.loc[np.isnan(values), 'residue']))}.")
    values[0] += residues["n_terminal_mass"].iloc[0]
    values[-1] += residues["c_terminal_mass"].iloc[0]
    return values


def error_blocks(  # noqa: PLR0913 # two tables, the residue masses and three tolerances or columns
    candidates: pd.DataFrame,
    references: pd.DataFrame,
    masses: dict[str, float],
    site_column: str,
    tolerance: float,
    same_mass: float,
) -> pd.DataFrame:
    """Every block of the wrong first candidates that differs from its reference.

    Parameters
    ----------
    candidates : pd.DataFrame
        Residues of wrong first candidates: ``spectra``, ``SPECTRUM_IDENTITY``, ``residue_index``, ``residue``,
        ``site_column``, ``n_terminal_mass`` and ``c_terminal_mass``.
    references : pd.DataFrame
        Residues of their references with the same columns.
    masses : dict[str, float]
        Mass of every residue token, in Da.
    site_column : str
        Matched intensity of the site to the right of each residue; a site is covered when it is positive.
    tolerance : float
        Largest difference of two prefix masses that anchor, in Da.
    same_mass : float
        Largest difference of two residue masses that count as one, in Da.

    Returns
    -------
    pd.DataFrame
        One row per block: its spectrum, ``type``, the candidate residues ``start`` to ``stop`` (1-based,
        inclusive), the number of reference residues, and the coverage of its internal sites by b or y ions on
        the reference and the candidate side (``evidence``, ``candidate_evidence``).
    """
    reference_groups = dict(list(references.sort_values([*KEYS, "residue_index"]).groupby(KEYS, sort=False)))
    rows = []
    for key, candidate in candidates.sort_values([*KEYS, "residue_index"]).groupby(KEYS, sort=False):
        reference = reference_groups.get(key)
        if reference is None:
            continue
        candidate_mass = residue_mass_array(candidate, masses)
        reference_mass = residue_mass_array(reference, masses)
        blocks, unanchored = anchored_blocks(candidate_mass, reference_mass, tolerance)
        for index, (i0, i1, j0, j1) in enumerate(blocks):
            kind = (
                "unanchored"
                if index == unanchored
                else block_type(candidate_mass[i0:i1], reference_mass[j0:j1], same_mass)
            )
            if kind == "match":
                continue
            rows.append(
                dict(zip(KEYS, key, strict=True))
                | {
                    "type": kind,
                    "start": i0 + 1,
                    "stop": i1,
                    "n_reference": j1 - j0,
                    "evidence": internal_evidence(reference[site_column].to_numpy()[j0 : j1 - 1]),
                    "candidate_evidence": internal_evidence(candidate[site_column].to_numpy()[i0 : i1 - 1]),
                }
            )
    return pd.DataFrame(rows)


def internal_evidence(site_intensity: np.ndarray) -> str:
    """Whether a block's internal sites hold a b or y ion; blocks of one residue have no internal site."""
    if len(site_intensity) == 0:
        return "no internal site"
    return "covered" if np.nan_to_num(site_intensity).max() > 0 else "uncovered"


def block_localisation(first: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """How often the lowest-scoring residue of a candidate with one error block lies inside that block.

    The rate for a residue drawn at random, the block's share of the candidate's residues, is the reference.
    """
    single = blocks[blocks.groupby(KEYS)["type"].transform("size") == 1]
    candidates = first.merge(single, on=KEYS)
    candidates["inside"] = candidates["residue_index"].between(candidates["start"], candidates["stop"])
    rows = []
    for (kind, evidence), group in candidates.groupby(["type", "evidence"]):
        per_candidate = group.groupby(KEYS)
        row = {"type": kind, "evidence": evidence, "candidates": per_candidate.ngroups}
        row["random"] = per_candidate["inside"].mean().mean()
        for column in SCORES:
            row[column] = group.loc[per_candidate[column].idxmin(), "inside"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def group_order(frame: pd.DataFrame) -> list[str]:
    """Block types and evidence classes present in ``frame``, in plotting order."""
    present = set(zip(frame["type"], frame["evidence"], strict=True))
    return [f"{kind}, {evidence}" for kind in BLOCK_TYPES for evidence in EVIDENCE if (kind, evidence) in present]


def draw_block_counts(ax: Axes, blocks: pd.DataFrame) -> None:
    """Stacked counts of error blocks by type and internal-site evidence on the reference."""
    counts = pd.crosstab(blocks["type"], blocks["evidence"]).reindex(index=BLOCK_TYPES, columns=EVIDENCE).fillna(0)
    bottom = np.zeros(len(counts))
    for evidence, color in EVIDENCE_COLORS.items():
        ax.bar(np.arange(len(counts)), counts[evidence], bottom=bottom, color=color, label=evidence)
        bottom += counts[evidence].to_numpy()
    ax.set_xticks(np.arange(len(counts)), counts.index, rotation=30)
    ax.set_ylabel("error blocks")
    ax.legend(title="internal sites, reference", frameon=False, fontsize=5, title_fontsize=5)
    stylize(ax)


def draw_block_scores(ax: Axes, in_block: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Mean head score and decoder probability of the residues inside error blocks, by type and evidence."""
    groups = in_block.assign(group=in_block["type"] + ", " + in_block["evidence"])
    tables = []
    for offset, (column, label) in zip((-0.15, 0.15), SCORES.items(), strict=True):
        table = mean_intervals(groups, "group", column).reindex(order)
        ax.errorbar(
            np.arange(len(order)) + offset,
            table["mean"],
            yerr=[table["mean"] - table["low"], table["high"] - table["mean"]],
            color=SCORE_COLORS[column],
            marker="o",
            markersize=2,
            linestyle="none",
            capsize=1.5,
            label=label,
        )
        tables.append(table.assign(value=column))
    ax.set_xticks(np.arange(len(order)), order, rotation=60, ha="right", fontsize=4.5)
    ax.set_ylabel("mean score of block residues")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5)
    stylize(ax)
    return pd.concat(tables)


def draw_localisation(ax: Axes, localisation: pd.DataFrame) -> None:
    """Share of candidates whose lowest-scoring residue lies inside their only error block."""
    table = localisation.set_index(localisation["type"] + ", " + localisation["evidence"]).reindex(
        group_order(localisation)
    )
    positions = np.arange(len(table))
    bars = [(column, label, SCORE_COLORS[column]) for column, label in SCORES.items()]
    for offset, (column, label, color) in zip(
        (-0.2, 0.0, 0.2), [*bars, ("random", "random residue", INK)], strict=True
    ):
        ax.bar(positions + offset, table[column], width=0.2, color=color, label=label)
    ax.set_xticks(positions, table.index, rotation=60, ha="right", fontsize=4.5)
    ax.set_ylabel("lowest-scoring residue inside the block")
    ax.set_ylim(0, 1.35)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="upper left", frameon=False, fontsize=5)
    stylize(ax)


def plot_error_blocks(  # noqa: PLR0913 # residues, references, terminal masses, masses, ions, output and tolerance
    residues: pd.DataFrame,
    references: pd.DataFrame,
    terminal: pd.DataFrame,
    masses: dict[str, float],
    ions: Ions,
    figure_dir: Path,
    tolerance: float,
) -> None:
    """Kinds of errors of wrong first candidates, their internal-site evidence and how the scores mark them."""
    wrong = residues["candidate_correct"].isin([False]) & residues["matches_precursor"].astype(bool)
    first = residues[(residues["beam_rank"] == 0) & wrong].merge(terminal, on=KEYS, validate="many_to_one")
    site_column = site_columns(ions)[1]
    blocks = error_blocks(first, references, masses, site_column, tolerance, same_mass=0.001)
    blocks.to_csv(figure_dir / "error_blocks.csv", index=False)
    logger.info(
        "Error blocks of {:,} wrong first candidates:\n{}",
        blocks.groupby(KEYS).ngroups,
        pd.crosstab(blocks["type"], blocks["evidence"]),
    )
    in_block = first.merge(blocks, on=KEYS)
    in_block = in_block[in_block["residue_index"].between(in_block["start"], in_block["stop"])]
    localisation = block_localisation(first, blocks)

    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN, 2.5))
    draw_block_counts(axes[0, 0], blocks)
    scores = draw_block_scores(axes[0, 1], in_block, group_order(blocks))
    draw_localisation(axes[0, 2], localisation)
    scores.to_csv(figure_dir / "error_block_scores.csv")
    localisation.to_csv(figure_dir / "error_block_localisation.csv", index=False)
    logger.info("Lowest-scoring residue inside the only error block:\n{}", localisation)
    save(fig, figure_dir, "error_blocks")
