"""How many residue sequences fit the gap between the covered cleavage sites around each residue.

A residue whose flanking sites have no matched fragment can only be read from the mass between the nearest covered
sites on either side, the gap. The gap of residue ``r`` runs from the last covered site before it to the first
covered site after it; the termini bound a gap where no site is covered on that side, through the precursor mass.
The fewer residue sequences fit the gap mass, the less the missing fragments matter.

Sequences are counted in order and of any length, so a gap of ``N`` is also fitted by ``GG``, and a gap of ``AS``
by ``SA``, ``GT`` and ``TG``. The default count uses the unmodified amino acids, with isoleucine and leucine as one
mass, and holds for gaps without modified residues; the modified count uses every residue token of the vocabulary.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from alphanovo.utils.figures.colors import BLUE, INK, ORANGE, RED
from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.prediction_speclib_writer import CANDIDATE_IDENTITY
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

CANDIDATE_KEYS = ["spectra", *CANDIDATE_IDENTITY]
GAP_LENGTH_MAX = 6
GAP_LENGTH_COLORS = {2: BLUE, 3: ORANGE, 4: RED}


def gap_bounds(residues: pd.DataFrame, ions: Ions) -> pd.DataFrame:
    """Sites that bound the gap of every residue of annotated candidates.

    Parameters
    ----------
    residues : pd.DataFrame
        Residues of whole candidates with ``CANDIDATE_KEYS``, ``residue_index``, ``n_residues`` and the site
        intensities of ``ions``.

    Returns
    -------
    pd.DataFrame
        ``gap_left`` and ``gap_right``, the last covered site before the residue and the first covered site after
        it (0 and ``n_residues`` at the termini), aligned with ``residues``.
    """
    _, right_column = site_columns(ions)
    ordered = residues.sort_values([*CANDIDATE_KEYS, "residue_index"], kind="stable")
    groups = [ordered[key] for key in CANDIDATE_KEYS]
    covered = ordered[right_column].fillna(0.0).to_numpy() > 0
    index = ordered["residue_index"].to_numpy()
    before = pd.Series(np.where(covered, index, 0), index=ordered.index).groupby(groups).cummax()
    left = before.groupby(groups).shift(1, fill_value=0)
    after = pd.Series(np.where(covered, index, ordered["n_residues"].to_numpy()), index=ordered.index)
    right = after.iloc[::-1].groupby([group.iloc[::-1] for group in groups]).cummin().iloc[::-1]
    return pd.DataFrame({"gap_left": left, "gap_right": right}).reindex(residues.index)


def prefix_at(residues: pd.DataFrame, values: np.ndarray, site: np.ndarray) -> np.ndarray:
    """Sum of ``values`` over the residues up to ``site`` of each residue's candidate, 0 at site 0."""
    keyed = residues[CANDIDATE_KEYS].assign(residue_index=residues["residue_index"].to_numpy())
    prefix = pd.Series(values, index=residues.index).groupby([residues[key] for key in CANDIDATE_KEYS]).cumsum()
    lookup = pd.Series(prefix.to_numpy(), index=pd.MultiIndex.from_frame(keyed))
    found = lookup.reindex(pd.MultiIndex.from_frame(keyed.assign(residue_index=site))).to_numpy()
    return np.where(site == 0, 0.0, found)


def sequence_counts(masses: np.ndarray, mass_max: float, resolution: float) -> np.ndarray:
    """Number of ordered residue sequences of every total mass, on a grid of ``resolution`` Da.

    Element ``i`` counts the sequences whose summed, grid-rounded residue masses equal ``i * resolution``; the empty
    sequence counts at 0 Da.
    """
    steps = np.unique(np.rint(np.asarray(masses) / resolution).astype(np.int64))
    if steps.min() <= 0:
        raise ValueError(f"Residue masses must be positive, got {masses}.")
    counts = np.zeros(int(np.ceil(mass_max / resolution)) + 1)
    counts[0] = 1.0
    # Every count depends only on counts at least one lightest residue lower, so blocks of that width are final.
    width = int(steps.min())
    for start in range(width, len(counts), width):
        stop = min(start + width, len(counts))
        for step in steps:
            source_start, source_stop = start - step, stop - step
            if source_stop <= 0:
                continue
            offset = max(0, -source_start)
            counts[start + offset : stop] += counts[source_start + offset : source_stop]
    return counts


def fitting_sequences(gap_mass: np.ndarray, masses: np.ndarray, tolerance: float, resolution: float) -> np.ndarray:
    """Number of residue sequences whose mass lies within ``tolerance`` Da of each gap mass."""
    counts = sequence_counts(masses, float(np.nanmax(gap_mass)) + 2 * tolerance, resolution)
    half_width = round(tolerance / resolution)
    within = np.convolve(counts, np.ones(2 * half_width + 1), mode="same")
    position = np.rint(np.nan_to_num(gap_mass) / resolution).astype(np.int64)
    return np.where(np.isnan(gap_mass), np.nan, within[np.clip(position, 0, len(within) - 1)])


def gap_table(
    residues: pd.DataFrame, masses: dict[str, float], ions: Ions, tolerance: float, resolution: float
) -> pd.DataFrame:
    """First-candidate residues with their gap and the residue sequences that fit its mass.

    Parameters
    ----------
    residues : pd.DataFrame
        Residue table rows of whole candidates.
    masses : dict[str, float]
        Mass of every residue token; the unmodified amino acids are its one-letter tokens.
    ions : Ions
        Ion types that cover a site.
    tolerance, resolution : float
        Mass tolerance of a fitting sequence and grid of the count, in Da.

    Returns
    -------
    pd.DataFrame
        ``residues`` of annotated candidates with ``gap_left``, ``gap_right``, ``gap_length``, ``gap_terminal``
        (a terminus bounds the gap), ``gap_mass``, ``gap_modified`` and the log10 counts
        ``fitting_sequences`` (unmodified amino acids, NaN for modified gaps) and ``fitting_sequences_modified``.
    """
    left_column, right_column = site_columns(ions)
    annotated = (residues[left_column].notna() | residues[right_column].notna()).groupby(
        [residues[key] for key in CANDIDATE_KEYS]
    ).transform("all") & (residues["n_residues"] > 1)
    table = residues[annotated.to_numpy()].reset_index(drop=True)
    table = table.join(gap_bounds(table, ions))
    unknown = sorted(set(table["residue"]) - set(masses))
    if unknown:
        raise ValueError(f"No mass for the residue tokens {unknown}.")
    mass = table["residue"].map(masses).to_numpy(dtype=np.float64)
    modified = (table["residue"].str.len() > 1).to_numpy(dtype=np.float64)
    left, right = table["gap_left"].to_numpy(), table["gap_right"].to_numpy()
    table["gap_length"] = right - left
    table["gap_terminal"] = (left == 0) | (right == table["n_residues"].to_numpy())
    table["gap_mass"] = prefix_at(table, mass, right) - prefix_at(table, mass, left)
    table["gap_modified"] = prefix_at(table, modified, right) - prefix_at(table, modified, left) > 0
    unmodified = np.array([value for token, value in masses.items() if len(token) == 1])
    with np.errstate(divide="ignore"):
        table["fitting_sequences"] = np.log10(
            fitting_sequences(
                table["gap_mass"].where(~table["gap_modified"]).to_numpy(), unmodified, tolerance, resolution
            )
        )
        table["fitting_sequences_modified"] = np.log10(
            fitting_sequences(table["gap_mass"].to_numpy(), np.array(list(masses.values())), tolerance, resolution)
        )
    own = table["fitting_sequences_modified"] < 0
    if own.any():
        raise ValueError(f"{int(own.sum())} gaps are not fitted by their own residues; widen the tolerance.")
    return table


def plot_gap_ambiguity(table: pd.DataFrame, figure_dir: Path) -> None:
    """Scores and fraction right by gap length, and, within gap lengths, against the sequences that fit the gap.

    ``table`` is the output of :func:`gap_table` for first candidates.
    """
    labelled = table[table["residue_correct"].notna()].assign(
        right=lambda frame: frame["residue_correct"].astype(float)
    )
    logger.info(
        "Gaps: {:,} residues, {:.1%} in terminal gaps, {:.1%} in gaps with a modified residue.",
        len(table),
        table["gap_terminal"].mean(),
        table["gap_modified"].mean(),
    )
    table = table.assign(gap_length_bin=table["gap_length"].clip(upper=GAP_LENGTH_MAX))
    labelled = labelled.assign(gap_length_bin=labelled["gap_length"].clip(upper=GAP_LENGTH_MAX))

    fig, axes = create_figure(2, 2, figsize=(FULL_WIDTH_IN, 4.6))
    tables = []
    ax = axes[0, 0]
    for terminal, style in ((False, "-"), (True, "--")):
        part = table[table["gap_terminal"] == terminal]
        side = "terminal" if terminal else "interior"
        for column, label in SCORES.items():
            summary = mean_intervals(part, "gap_length_bin", column)
            draw_mean_line(ax, summary, SCORE_COLORS[column], f"{label}, {side}", linestyle=style)
            tables.append(summary.assign(panel="gap_length", value=column, gap=side))
        summary = mean_intervals(labelled[labelled["gap_terminal"] == terminal], "gap_length_bin", "right")
        draw_mean_line(ax, summary, INK, f"fraction right, {side}", linestyle=style)
        tables.append(summary.assign(panel="gap_length", value="fraction_right", gap=side))
    ax.set_xticks(range(1, GAP_LENGTH_MAX + 1), [*map(str, range(1, GAP_LENGTH_MAX)), f"{GAP_LENGTH_MAX}+"])
    ax.set_xlabel("residues between covered sites")
    ax.set_ylabel("mean")
    ax.legend(frameon=False, fontsize=4.5)
    stylize(ax)

    interior = labelled[~labelled["gap_terminal"] & labelled["fitting_sequences"].notna()]
    panels = [
        (axes[0, 1], interior[interior["residue_correct"] == True], "aa_score", "right residues"),  # noqa: E712
        (axes[1, 0], interior[interior["residue_correct"] == True], "decoder_probability", "right residues"),  # noqa: E712
        (axes[1, 1], interior, "right", "all labelled residues"),
    ]
    correlations = []
    for ax, part, column, title in panels:
        for length, color in GAP_LENGTH_COLORS.items():
            group = part[part["gap_length"] == length]
            group = group.assign(bin=pd.qcut(group["fitting_sequences"], 5, labels=False, duplicates="drop"))
            summary = mean_intervals(group, "bin", column)
            summary.index = group.groupby("bin")["fitting_sequences"].median().to_numpy()
            draw_mean_line(ax, summary, color, f"{length} residues")
            tables.append(summary.assign(panel=title, value=column, gap=f"interior {length}"))
            correlations.append(
                {
                    "population": title,
                    "value": column,
                    "gap_length": length,
                    "spearman": group["fitting_sequences"].corr(group[column], method="spearman"),
                    "n": len(group),
                }
            )
        ax.set_xlabel("log10 sequences that fit the gap mass")
        ax.set_ylabel("fraction right" if column == "right" else SCORES[column])
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=5)
        stylize(ax)
    pd.concat(tables).to_csv(figure_dir / "gap_ambiguity.csv")
    correlations = pd.DataFrame(correlations)
    correlations.to_csv(figure_dir / "gap_ambiguity_correlations.csv", index=False)
    logger.info("Spearman of fitting sequences and score within interior gap lengths:\n{}", correlations)
    save(fig, figure_dir, "gap_ambiguity")
