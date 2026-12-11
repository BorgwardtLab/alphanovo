"""Exploratory figures of the head's per-residue probability against the fragment evidence of each residue.

Reads the tables of the experiment's entry points for every configured spectra name and writes PNG
and PDF figures with their summary tables under ``<output_dir>/figures/``:

``support_classes``
    ECDF of ``aa_score`` by the number of flanking cleavage sites with matched fragments, for all residues and
    for right and wrong residues of labelled spectra (output 1), and its median within bins of the candidate's
    calibrated score.
``dose_response``
    Mean ``aa_score`` against the matched intensity of the flanking sites of interior residues (output 2).
``head_against_decoder``
    The ECDFs of ``support_classes`` with the generating decoder's teacher-forced token probability beside the
    head's residue probability (output 3).
``error_localisation``
    In wrong first candidates that match the precursor, how often the lowest-scoring residues are wrong, against
    picking residues at random (output 5).
``score_densities``
    Residue counts of right and wrong residues by score and calibration in equal-width bins with intervals
    resampled by spectrum, per digest regime, laid out like the peptide-level figure (``score_densities.py``).
``calibration``
    Observed against stated error, ``1 - probability``, on log axes with intervals resampled by spectrum; the
    stated error of the wrong residues; and residue precision against the fraction retained (output 6).
    ``confident_mistakes.csv`` counts the wrong residues at or above 0.9, 0.99 and 0.999 per spectra name.
``ablation_profile`` and ``ablation_example``
    Change of ``aa_score`` by residue offset from the cleavage site whose peaks were removed, against removing as
    many unmatched peaks, and one spectrum's change by removed site and residue (output 4).
``example_spectrum``
    One annotated spectrum with its residues coloured by ``aa_score`` (output 7), chosen by a stated rule.
``predicted_fragments_<instrument>``
    For first-candidate residues without a b or y ion at either flanking site, the head's and the decoder's
    probability and the fraction of right residues against the b and y intensity AlphaPeptDeep predicts at those
    sites, and the same comparison within candidates (``predicted_fragments.py``).
``gap_ambiguity``
    Scores and fraction right by the number of residues between covered sites, and against the number of residue
    sequences that fit the mass between them (``gap_ambiguity.py``).
``sequence_tags``
    Precision of the runs of residues a score keeps, against the fraction of residues they hold
    (``sequence_tags.py``).
``error_blocks``
    Kinds of differences between wrong first candidates and their references, the coverage of the sites that tell
    them apart, and how often the lowest score falls inside the difference (``error_blocks.py``).
``candidate_edits``, ``phospho_moves``, ``swap_evidence``, ``peak_scaling`` and ``ion_series``
    Responses to mass-preserving candidate edits, spectrum edits, scaled peaks and removed ion series
    (``perturbation_figures.py``).
``baseline_residues``
    Residue AUC, error localisation and calibration of other models' per-residue scores on the same spectra.

Coverage counts a site as covered when its matched intensity is above zero, over all annotated ion types or
over b and y ions without losses (``--ions``).
"""

import re
from pathlib import Path
from typing import Annotated, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from alphabase.peptide.fragment import FRAGMENT_TYPES
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from pyprojroot import here

from alphanovo.utils.figures.colors import BLUE, INK, MUTED, ORANGE, RED
from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.figures.spectra import draw_spectrum, fit_spectrum_headroom
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prediction_speclib_writer import (
    CANDIDATE_IDENTITY,
    SPECTRUM_IDENTITY,
    annotate_predictions,
)
from experiments.aa_score_fragment_evidence.baseline_residues import plot_baseline_residues
from experiments.aa_score_fragment_evidence.error_blocks import candidate_terminal_masses, plot_error_blocks
from experiments.aa_score_fragment_evidence.figure_helpers import (
    CORRECTNESS,
    FULL_WIDTH_IN,
    SCORE_COLORS,
    SCORES,
    SUPPORT_CLASSES,
    Ions,
    checkpoint_alphabet,
    confident_mistakes,
    draw_mean_line,
    error_reliability,
    load_named_tables,
    load_tables,
    lowest_scores_wrong,
    mean_intervals,
    precision_retained,
    residue_masses,
    save,
    site_columns,
    support_class,
    within_group_spearman,
)
from experiments.aa_score_fragment_evidence.gap_ambiguity import gap_table, plot_gap_ambiguity
from experiments.aa_score_fragment_evidence.perturbation_figures import (
    plot_candidate_edits,
    plot_ion_series,
    plot_peak_scaling,
    plot_phospho_moves,
    plot_swap_evidence,
)
from experiments.aa_score_fragment_evidence.residue_table import DEFAULT_CONFIG, load_config, spectrum_paths
from experiments.aa_score_fragment_evidence.score_densities import plot_score_densities
from experiments.aa_score_fragment_evidence.sequence_tags import plot_sequence_tags

SUPPORT_STYLE = {
    "0 of 2": (RED, "-"),
    "1 of 2": (ORANGE, "-"),
    "2 of 2": (BLUE, "-"),
    "0 of 1": (RED, ":"),
    "1 of 1": (BLUE, ":"),
}
OFFSET_MAX = 6
# Half-decade bins of the stated error resolve the high-confidence tail, where most residues lie.
ERROR_EDGES = np.array([0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0])
ERROR_BIN_RESIDUES_MIN = 1000
CONFIDENT_THRESHOLDS = (0.9, 0.99, 0.999)
Flank = Literal["weaker", "sum"]


def flank_intensity(residues: pd.DataFrame, ions: Ions, flank: Flank) -> pd.Series:
    """Matched intensity of the two flanking sites of interior residues: the weaker one or their sum."""
    left, right = (residues[column] for column in site_columns(ions))
    combined = np.minimum(left, right) if flank == "weaker" else left + right
    return combined.where(left.notna() & right.notna())


def ecdf(values: np.ndarray, points: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Empirical cumulative distribution of ``values`` at ``points`` evenly spaced fractions."""
    fractions = np.linspace(0.0, 1.0, points)
    return np.quantile(values, fractions), fractions


def predicted_site_intensity(predicted: pd.DataFrame) -> pd.Series:
    """Predicted b and y intensity of every site, relative to the most intense predicted fragment of its candidate.

    Indexed by ``spectra``, ``CANDIDATE_IDENTITY`` and ``site``.
    """
    keys = ["spectra", *CANDIDATE_IDENTITY, "site"]
    intensity = predicted["predicted_b"] + predicted["predicted_y"]
    return intensity.set_axis(pd.MultiIndex.from_frame(predicted[keys]))


def flanking_predicted_intensity(residues: pd.DataFrame, intensity: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Predicted intensity of the sites before and after every residue, NaN where the site does not exist."""
    keys = ["spectra", *CANDIDATE_IDENTITY]

    def at(site: pd.Series) -> np.ndarray:
        index = pd.MultiIndex.from_frame(residues[keys].assign(site=site.to_numpy()))
        return intensity.reindex(index).to_numpy()

    return at(residues["residue_index"] - 1), at(residues["residue_index"])


def relative_position_bin(residues: pd.DataFrame, bins: int = 10) -> np.ndarray:
    """Bin of every residue's relative position, from the N-terminal residue (0) to the C-terminal one."""
    position = (residues["residue_index"] - 1) / (residues["n_residues"] - 1).clip(lower=1)
    return np.minimum((position * bins).astype(int), bins - 1).to_numpy()


def draw_support_ecdfs(ax: plt.Axes, residues: pd.DataFrame, score: str, title: str) -> None:
    """ECDF of ``score`` per support class."""
    for label in SUPPORT_CLASSES:
        values = residues.loc[residues["support"] == label, score].to_numpy()
        if len(values) == 0:
            continue
        color, style = SUPPORT_STYLE[label]
        ax.plot(*ecdf(values), color=color, linestyle=style, label=label)
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(SCORES[score])
    ax.set_ylabel("cumulative fraction")
    ax.legend(title="covered sites", frameon=False, fontsize=5, title_fontsize=5)
    stylize(ax)


def plot_support_classes(residues: pd.DataFrame, figure_dir: Path) -> None:
    """Output 1 and its stratification by calibrated score."""
    labelled = residues[residues["residue_correct"].notna()]
    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN, 2.4))
    draw_support_ecdfs(axes[0, 0], residues, "aa_score", "all residues")
    for ax, correct in zip((axes[0, 1], axes[0, 2]), (True, False), strict=True):
        draw_support_ecdfs(ax, labelled[labelled["residue_correct"] == correct], "aa_score", CORRECTNESS[correct][0])
    save(fig, figure_dir, "support_classes")

    correctness = residues["residue_correct"].astype("string").fillna("unlabelled")
    summary = residues.assign(correct=correctness).groupby(["support", "correct"], observed=True)["aa_score"]
    summary.describe().to_csv(figure_dir / "support_classes.csv")

    right = labelled[labelled["residue_correct"] == True]  # noqa: E712 # nullable boolean column
    bins = pd.qcut(right["calibrated_score"], 5, duplicates="drop")
    medians = right.assign(bin=bins).pivot_table(
        index="bin", columns="support", values="aa_score", aggfunc="median", observed=True
    )
    fig, axes = create_figure(1, 1, figsize=(3.5, 2.4))
    ax = axes[0, 0]
    for label in medians.columns:
        color, style = SUPPORT_STYLE[label]
        ax.plot(
            np.arange(len(medians)), medians[label], color=color, linestyle=style, marker="o", markersize=2, label=label
        )
    ax.set_xticks(np.arange(len(medians)), [f"{interval.right:.2f}" for interval in medians.index])
    ax.set_xlabel("calibrated score, upper edge of quintile")
    ax.set_ylabel("median head residue probability")
    ax.set_title("right residues")
    ax.legend(title="covered sites", frameon=False, fontsize=5, title_fontsize=5)
    stylize(ax)
    save(fig, figure_dir, "support_classes_by_calibrated_score")
    medians.to_csv(figure_dir / "support_classes_by_calibrated_score.csv")


def plot_dose_response(residues: pd.DataFrame, ions: Ions, flank: Flank, figure_dir: Path) -> None:
    """Output 2: mean ``aa_score`` in bins of flanking intensity, zero apart and deciles of the rest."""
    intensity = flank_intensity(residues, ions, flank)
    interior = residues.assign(intensity=intensity)[intensity.notna()]
    positive = interior["intensity"] > 0
    edges = np.unique(np.quantile(interior.loc[positive, "intensity"], np.linspace(0, 1, 11)))
    interior["bin"] = np.where(
        positive, np.searchsorted(edges, interior["intensity"], side="left").clip(1, len(edges) - 1), 0
    )
    groups = {"all residues": (interior, INK)}
    labelled = interior[interior["residue_correct"].notna()]
    for correct, (label, color) in CORRECTNESS.items():
        groups[label] = (labelled[labelled["residue_correct"] == correct], color)
    fig, axes = create_figure(1, 1, figsize=(3.5, 2.4))
    ax = axes[0, 0]
    tables = []
    for label, (group, color) in groups.items():
        table = mean_intervals(group, "bin", "aa_score")
        ax.errorbar(
            table.index,
            table["mean"],
            yerr=[table["mean"] - table["low"], table["high"] - table["mean"]],
            color=color,
            marker="o",
            markersize=2,
            capsize=1.5,
            label=label,
        )
        tables.append(table.assign(group=label))
    ax.set_xticks(np.arange(len(edges)), ["0", *[f"{edge:.2g}" for edge in edges[1:]]], rotation=45)
    ax.set_xlabel(f"{flank} flanking site intensity (fraction of total), bin upper edge")
    ax.set_ylabel("mean head residue probability")
    ax.legend(frameon=False, fontsize=5)
    stylize(ax)
    save(fig, figure_dir, "dose_response")
    pd.concat(tables).to_csv(figure_dir / "dose_response.csv")


def plot_head_against_decoder(residues: pd.DataFrame, figure_dir: Path) -> None:
    """Output 3: support-class ECDFs of the head's and the decoder's probability for right and wrong residues."""
    labelled = residues[residues["residue_correct"].notna()]
    fig, axes = create_figure(2, 2, figsize=(FULL_WIDTH_IN * 0.7, 4.6))
    for row, score in enumerate(SCORES):
        for column, correct in enumerate((True, False)):
            group = labelled[labelled["residue_correct"] == correct]
            draw_support_ecdfs(axes[row, column], group, score, CORRECTNESS[correct][0])
    save(fig, figure_dir, "head_against_decoder")


def plot_error_localisation(residues: pd.DataFrame, figure_dir: Path) -> None:
    """Output 5: lowest-scoring residues of wrong first candidates that match the precursor."""
    wrong = residues[
        (residues["beam_rank"] == 0)
        & (residues["candidate_correct"] == False)  # noqa: E712 # nullable boolean column
        & residues["matches_precursor"]
    ]
    right_count = wrong.groupby(CANDIDATE_IDENTITY)["residue_correct"].transform("sum")
    wrong = wrong[(right_count > 0) & (right_count < wrong["n_residues"])]
    rows = []
    for score in SCORES:
        for k in (1, 3):
            table = lowest_scores_wrong(wrong, score, k)
            rows.append(
                {
                    "score": score,
                    "k": k,
                    "observed": table["observed"].mean(),
                    "random": table["random"].mean(),
                    "candidates": len(table),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(figure_dir / "error_localisation.csv", index=False)
    fig, axes = create_figure(1, 1, figsize=(3.5, 2.4))
    ax = axes[0, 0]
    width = 0.25
    for offset, (score, label) in zip((-width, 0.0), SCORES.items(), strict=True):
        part = summary[summary["score"] == score]
        ax.bar(np.arange(2) + offset, part["observed"], width, color=SCORE_COLORS[score], label=label)
    part = summary[summary["score"] == "aa_score"]
    ax.bar(np.arange(2) + width, part["random"], width, color="white", edgecolor=INK, label="residues at random")
    ax.set_xticks(np.arange(2), ["lowest residue", "lowest three residues"])
    ax.set_ylabel("fraction holding a wrong residue")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5)
    stylize(ax)
    save(fig, figure_dir, "error_localisation")


def plot_calibration(residues: pd.DataFrame, figure_dir: Path) -> None:
    """Output 6: observed against stated error of the residue probabilities, how confident the wrong residues
    were, and precision against the fraction retained.
    """
    labelled = residues[residues["residue_correct"].notna()].assign(
        residue_correct=lambda frame: frame["residue_correct"].astype(bool)
    )
    correct = labelled["residue_correct"].to_numpy()
    spectrum = labelled.groupby(["spectra", *SPECTRUM_IDENTITY]).ngroup().to_numpy()
    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN, 2.3))
    tails, mistakes = [], []
    for score, label in SCORES.items():
        values = labelled[score].to_numpy()
        color = SCORE_COLORS[score]
        tail = error_reliability(values, correct, spectrum, ERROR_EDGES, n_min=ERROR_BIN_RESIDUES_MIN)
        shown = tail[tail["wrong"] > 0]
        axes[0, 0].errorbar(
            shown["stated"],
            shown["observed"],
            yerr=[shown["observed"] - shown["low"], shown["high"] - shown["observed"]],
            color=color,
            marker="o",
            markersize=2,
            capsize=1.5,
            label=label,
        )
        tails.append(tail.assign(score_name=score))
        wrong_stated = np.sort(1.0 - np.clip(values[~correct], 0.0, 1.0))
        axes[0, 1].step(
            wrong_stated,
            np.arange(1, len(wrong_stated) + 1) / len(wrong_stated),
            where="post",
            color=color,
            label=label,
        )
        mistakes.append(confident_mistakes(labelled, score, CONFIDENT_THRESHOLDS).assign(score_name=score))
        retained, precision = precision_retained(values, correct)
        axes[0, 2].plot(retained, precision, color=color, label=label)
    axes[0, 0].plot([1e-4, 1], [1e-4, 1], color=MUTED, linestyle="--", linewidth=0.5)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlabel("mean stated error in bin, 1 - probability")
    axes[0, 0].set_ylabel("fraction of residues wrong")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xlim(1e-4, 1)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_xlabel("stated error, 1 - probability")
    axes[0, 1].set_ylabel("fraction of wrong residues at or below")
    axes[0, 2].set_xlabel("fraction of residues retained")
    axes[0, 2].set_ylabel("fraction right among retained")
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2]):
        ax.legend(frameon=False, fontsize=5)
        stylize(ax)
    save(fig, figure_dir, "calibration")
    tail_table = pd.concat(tails)
    tail_table.to_csv(figure_dir / "calibration_error_scale.csv", index=False)
    mistake_table = pd.concat(mistakes)
    mistake_table.to_csv(figure_dir / "confident_mistakes.csv", index=False)
    logger.info("Observed against stated error:\n{}", tail_table)
    logger.info("Residues at or above each score:\n{}", mistake_table[mistake_table["spectra"] == "all"])


def plot_ablation(output_dir: Path, names: list[str], quantile: float, figure_dir: Path) -> None:
    """Output 4: profile of the change by offset from the removed site, and one spectrum's changes.

    The example is chosen among sampled spectra whose first candidate has 10 to 14 residues: the one at ``quantile``
    of the mean decrease of the two residues next to each removed site.
    """
    paths = [output_dir / name / "ablation.parquet" for name in names]
    if not all(path.exists() for path in paths):
        logger.warning("Skipping the ablation figures: no ablation table for {}.", [p for p in paths if not p.exists()])
        return
    ablation = pd.concat([pd.read_parquet(path).assign(spectra=name) for name, path in zip(names, paths, strict=True)])
    ablation = ablation[(ablation["ions"] == "all") & (ablation["factor"] == 0)]
    removed = ablation[(ablation["kind"] != "baseline") & (ablation["offset"].abs() <= OFFSET_MAX)]
    profile = mean_intervals(removed, ["kind", "offset"], "delta")
    profile.to_csv(figure_dir / "ablation_profile.csv")
    fig, axes = create_figure(1, 1, figsize=(3.5, 2.4))
    ax = axes[0, 0]
    for kind, color, label in (("site", RED, "peaks of the site"), ("control", MUTED, "as many unmatched peaks")):
        table = profile.loc[kind]
        ax.errorbar(
            table.index,
            table["mean"],
            yerr=[table["mean"] - table["low"], table["high"] - table["mean"]],
            color=color,
            marker="o",
            markersize=2,
            capsize=1.5,
            label=label,
        )
    ax.axhline(0, color=MUTED, linewidth=0.5, linestyle="--")
    ax.set_xticks([offset for offset in range(-OFFSET_MAX, OFFSET_MAX + 1) if offset != 0])
    ax.set_xlabel("residue offset from the removed cleavage site")
    ax.set_ylabel("mean change of head residue probability")
    ax.legend(frameon=False, fontsize=5, title="removed", title_fontsize=5)
    stylize(ax)
    save(fig, figure_dir, "ablation_profile")

    sites = ablation[ablation["kind"] == "site"]
    keys = ["spectra", *SPECTRUM_IDENTITY]
    flanking = sites[(sites["offset"].abs() == 1) & sites["n_residues"].between(10, 14)]
    decrease = (-flanking.groupby(keys)["delta"].mean()).sort_values(kind="stable")
    chosen = decrease.index[round(quantile * (len(decrease) - 1))]
    logger.info("Ablation example: {}.", chosen)
    example = sites.set_index(keys).sort_index().loc[chosen]
    grid = example.pivot_table(index="site", columns="residue_index", values="delta")
    limit = float(np.nanmax(np.abs(grid.to_numpy())))
    fig, axes = create_figure(1, 1, figsize=(3.5, 2.6))
    ax = axes[0, 0]
    image = ax.imshow(grid.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto", interpolation="none")
    ax.set_xticks(np.arange(grid.shape[1]), grid.columns)
    ax.set_yticks(np.arange(grid.shape[0]), grid.index)
    ax.set_xlabel("residue")
    ax.set_ylabel("removed cleavage site")
    fig.colorbar(image, ax=ax, label="change of head residue probability")
    stylize(ax)
    save(fig, figure_dir, "ablation_example")
    example.reset_index().to_csv(figure_dir / "ablation_example.csv", index=False)


def site_alignment(first: pd.DataFrame, intensity: pd.Series) -> pd.Series:
    """Median per-candidate Spearman of predicted and observed b/y site intensity of right first candidates.

    Indexed by the shift of the prediction in sites; the correlation must peak at no shift. Site k is the right
    flank of residue k.
    """
    keys = ["spectra", *CANDIDATE_IDENTITY]
    right = first[(first["candidate_correct"] == True) & (first["residue_index"] < first["n_residues"])]  # noqa: E712
    alignment = {}
    for shift in (-1, 0, 1):
        index = pd.MultiIndex.from_frame(right[keys].assign(site=right["residue_index"] + shift))
        paired = right.assign(predicted=intensity.reindex(index).to_numpy()).dropna(subset=["predicted"])
        alignment[shift] = within_group_spearman(paired, keys, "predicted", "site_right_intensity_by").median()
    return pd.Series(alignment, name="median_rho").rename_axis("shift")


def within_candidate_expectation(uncovered: pd.DataFrame) -> pd.DataFrame:
    """Mean within-candidate Spearman of expectation and score over candidates with three or more such residues.

    The position-adjusted rows first subtract the mean expectation and score of each relative position bin, so
    that a shared dependence on position does not enter the correlation.
    """
    keys = ["spectra", *CANDIDATE_IDENTITY]
    several = uncovered[uncovered.groupby(keys)["expected"].transform("size") >= 3]
    position = relative_position_bin(several)
    adjusted = several.assign(
        **{
            column: several[column] - several.groupby(position)[column].transform("mean")
            for column in ("expected", *SCORES)
        }
    )
    rows = []
    for adjustment, frame in (("", several), (", position-adjusted", adjusted)):
        populations = {"all": frame, "right candidates": frame[frame["candidate_correct"] == True]}  # noqa: E712
        for population, group in populations.items():
            for column in SCORES:
                rho = within_group_spearman(group, keys, "expected", column).dropna()
                error = 1.96 * rho.std(ddof=1) / np.sqrt(len(rho))
                rows.append(
                    {
                        "population": population + adjustment,
                        "score": column,
                        "mean": rho.mean(),
                        "error": error,
                        "n": len(rho),
                    }
                )
    return pd.DataFrame(rows)


def plot_predicted_fragments(
    residues: pd.DataFrame, output_dir: Path, names: list[str], instrument: str, figure_dir: Path
) -> None:
    """Head and decoder probability of residues without flanking b or y ions against AlphaPeptDeep's expectation.

    The expectation of a residue is the predicted b and y intensity of its two flanking sites; residues count as
    uncovered when neither flanking site has a matched b or y ion.
    """
    paths = [output_dir / name / f"predicted_fragments_{instrument}.parquet" for name in names]
    if not all(path.exists() for path in paths):
        logger.warning("Skipping the AlphaPeptDeep figure: no prediction in {}.", [p for p in paths if not p.exists()])
        return
    predicted = pd.concat([pd.read_parquet(p).assign(spectra=n) for n, p in zip(names, paths, strict=True)])
    intensity = predicted_site_intensity(predicted)
    first = residues[residues["beam_rank"] == 0].reset_index(drop=True)
    alignment = site_alignment(first, intensity)
    logger.info(
        "Median per-candidate Spearman of predicted and observed b/y site intensity by shift: {}.", alignment.to_dict()
    )
    alignment.to_csv(figure_dir / f"predicted_alignment_{instrument}.csv")

    left, right = flanking_predicted_intensity(first, intensity)
    first = first.assign(expected=left + right, support_by=support_class(first, "by"))
    uncovered = first[(first["support_by"] == "0 of 2") & first["expected"].notna()].copy()
    edges = np.unique(np.quantile(uncovered["expected"], np.linspace(0, 1, 11)))
    uncovered["bin"] = np.searchsorted(edges, uncovered["expected"], side="left").clip(1, len(edges) - 1)
    labelled = uncovered[uncovered["residue_correct"].notna()]
    groups = {
        "all residues": uncovered,
        "right residues": labelled[labelled["residue_correct"] == True],  # noqa: E712
    }

    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN, 2.4))
    tables = []
    for ax, (title, group) in zip((axes[0, 0], axes[0, 1]), groups.items(), strict=True):
        for column, label in SCORES.items():
            table = mean_intervals(group, "bin", column)
            draw_mean_line(ax, table, SCORE_COLORS[column], label)
            tables.append(table.assign(group=title, value=column))
        ax.set_xticks(np.arange(1, len(edges)), [f"{edge:.2g}" for edge in edges[1:]], rotation=45)
        ax.set_xlabel("predicted b/y intensity of the flanking sites, bin upper edge")
        ax.set_ylabel("mean")
        ax.set_title(title)
        stylize(ax)
    table = mean_intervals(labelled.assign(right=labelled["residue_correct"].astype(float)), "bin", "right")
    draw_mean_line(axes[0, 0], table, INK, "fraction right")
    tables.append(table.assign(group="all residues", value="fraction_right"))
    pd.concat(tables).to_csv(figure_dir / f"predicted_fragments_{instrument}.csv")

    within = within_candidate_expectation(uncovered)
    within.to_csv(figure_dir / f"predicted_fragments_within_{instrument}.csv", index=False)
    ax = axes[0, 2]
    for offset, column in zip((-0.1, 0.1), SCORES, strict=True):
        part = within[within["score"] == column]
        ax.errorbar(
            np.arange(len(part)) + offset,
            part["mean"],
            yerr=part["error"],
            color=SCORE_COLORS[column],
            marker="o",
            markersize=3,
            linestyle="none",
            capsize=1.5,
            label=SCORES[column],
        )
    ax.axhline(0, color=MUTED, linewidth=0.5, linestyle="--")
    ax.set_xticks(
        np.arange(len(part)),
        part["population"].str.replace(", position-adjusted", "\nadjusted").str.replace(" candidates", ""),
    )
    ax.set_xlim(-0.5, len(part) - 0.5)
    ax.set_ylabel("within-candidate Spearman")
    stylize(ax)
    for ax, location in zip((axes[0, 0], axes[0, 1], axes[0, 2]), ("center right", "best", "best"), strict=True):
        ax.legend(frameon=False, fontsize=5, loc=location)
    save(fig, figure_dir, f"predicted_fragments_{instrument}")


def example_candidate(residues: pd.DataFrame, quantile: float) -> pd.Series:
    """The first candidate shown in the example spectrum, by a stated rule.

    Eligible are right first candidates of 8 to 16 residues with at least two adjacent residues that have no
    covered flanking site. Their gap is the mean ``aa_score`` of residues with a covered site minus that of
    residues without one; the candidate at ``quantile`` of the gaps is shown.
    """
    first = residues[(residues["beam_rank"] == 0) & (residues["candidate_correct"] == True)]  # noqa: E712
    first = first[first["n_residues"].between(8, 16) & first["support"].notna()]
    first = first.assign(unsupported=first["support"].isin(["0 of 2", "0 of 1"]))
    keys = ["spectra", *CANDIDATE_IDENTITY]
    first = first.sort_values([*keys, "residue_index"])
    previous = first.groupby(keys)["unsupported"].shift(fill_value=False).astype(bool)
    adjacent = (first["unsupported"] & previous).groupby([first[key] for key in keys]).any()
    means = first.pivot_table(index=keys, columns="unsupported", values="aa_score", aggfunc="mean")
    gap = means.get(False) - means.get(True) if {False, True} <= set(means.columns) else pd.Series(dtype=float)
    eligible = gap[adjacent.reindex(gap.index, fill_value=False)].dropna().sort_values(kind="stable")
    if eligible.empty:
        raise ValueError("No right first candidate has two adjacent residues without covered sites.")
    position = round(quantile * (len(eligible) - 1))
    logger.info(
        "Example spectrum: candidate {} of {:,} eligible, gap {:.3f}.", position, len(eligible), eligible.iloc[position]
    )
    return pd.Series(dict(zip(keys, eligible.index[position], strict=True)))


def plot_example_spectrum(residues: pd.DataFrame, config: dict, quantile: float, figure_dir: Path) -> None:
    """Output 7: the spectrum of the example candidate with its residues coloured by ``aa_score``.

    The sequence marks the sites covered by b and y ions without losses, whatever ion types chose the example.
    """
    chosen = example_candidate(residues, quantile)
    candidate = residues[
        (residues["spectra"] == chosen["spectra"])
        & (residues["source_file"] == chosen["source_file"])
        & (residues["spec_idx"] == chosen["spec_idx"])
        & (residues["beam_rank"] == chosen["beam_rank"])
    ].sort_values("residue_index")
    tokens = pd.read_parquet(
        here() / config["output_dir"] / chosen["spectra"] / "candidates.parquet",
        columns=[*CANDIDATE_IDENTITY, "sequence", "mods", "mod_sites"],
        filters=[("source_file", "==", chosen["source_file"]), ("spec_idx", "==", int(chosen["spec_idx"]))],
    )
    tokens = tokens[tokens["beam_rank"] == chosen["beam_rank"]].reset_index(drop=True)
    source = spectrum_source(spectrum_paths(config, chosen["spectra"]), chosen["source_file"], int(chosen["spec_idx"]))
    _, library = annotate_predictions(
        predictions=tokens[CANDIDATE_IDENTITY],
        decoded=tokens[["sequence", "mods", "mod_sites"]],
        speclib_flat=source,
        workers=1,
        build_speclib=True,
    )
    logger.info("Example spectrum: {}.", chosen.to_dict())
    peaks = library.fragment_df
    peaks = peaks.assign(intensity=peaks["intensity"] / peaks["intensity"].max())
    series = peaks["type"].map({FRAGMENT_TYPES["b"].series_id: "b", FRAGMENT_TYPES["y"].series_id: "y"})
    fragments = peaks[series.notna() & (peaks["loss_type"] == 0)].assign(series=series)

    fig, axes = create_figure(1, 1, figsize=(FULL_WIDTH_IN * 0.7, 2.6))
    ax = axes[0, 0]
    sequence = "".join(residue_letter(residue) for residue in candidate["residue"])
    coverage = draw_spectrum(ax, peaks, fragments, sequence, label_offsets={})
    colormap = plt.get_cmap("viridis")
    for letter, score in zip(coverage[: len(sequence)], candidate["aa_score"], strict=True):
        red, green, blue, _ = colormap(score)
        letter.set_color(INK if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.5 else "white")
        letter.set_bbox({"facecolor": colormap(score), "edgecolor": "none", "pad": 0.2})
    fit_spectrum_headroom(ax, coverage)
    fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=colormap), ax=ax, label="head residue probability")
    stylize(ax)
    save(fig, figure_dir, "example_spectrum")
    candidate.to_csv(figure_dir / "example_spectrum.csv", index=False)


def residue_letter(residue: str) -> str:
    """One-letter code of a residue token, lower case when it carries a modification such as ``[Oxidation@M]``."""
    if len(residue) == 1:
        return residue
    site = re.search(r"@([A-Z])", residue)
    if site is None:
        raise ValueError(f"No residue in the modification token {residue!r}.")
    return site.group(1).lower()


def spectrum_source(paths: list[Path], source_file: str, spec_idx: int) -> SpecLibFlat:
    """The stored spectrum ``(source_file, spec_idx)`` alone, as annotation reads it."""
    for path in paths:
        library = SpecLibFlat()
        library.load_hdf(str(path), load_mod_seq=False)
        precursors = library.precursor_df
        match = precursors[(precursors["source_file"] == source_file) & (precursors["spec_idx"] == spec_idx)]
        if len(match):
            row = match.iloc[0]
            start, stop = int(row["flat_frag_start_idx"]), int(row["flat_frag_stop_idx"])
            source = SpecLibFlat()
            source._precursor_df = match.assign(flat_frag_start_idx=0, flat_frag_stop_idx=stop - start).reset_index(
                drop=True
            )
            source._fragment_df = library.fragment_df.iloc[start:stop].reset_index(drop=True)
            return source
    raise ValueError(f"No stored spectrum ({source_file!r}, {spec_idx}) in {paths}.")


app = typer.Typer(add_completion=False)


@app.command()
def main(  # noqa: PLR0913 # one argument per CLI option
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
    ions: Annotated[str, typer.Option(help="Ion types that cover a site: all or by.")] = "all",
    flank: Annotated[str, typer.Option(help="Flanking intensity of output 2: weaker or sum.")] = "weaker",
    all_candidates: Annotated[bool, typer.Option(help="Use every scored candidate, not only the first.")] = False,  # noqa: FBT002
    example_quantile: Annotated[float, typer.Option(help="Quantile of the effect shown by the two examples.")] = 0.9,
    peptdeep_instrument: Annotated[
        str, typer.Option(help="Instrument setting of the AlphaPeptDeep prediction.")
    ] = "Lumos",
    gap_tolerance: Annotated[float, typer.Option(help="Mass tolerance of a sequence that fits a gap, in Da.")] = 0.02,
    gap_resolution: Annotated[float, typer.Option(help="Mass grid of the gap sequence count, in Da.")] = 0.001,
    anchor_tolerance: Annotated[
        float, typer.Option(help="Largest difference of candidate and reference prefix masses that anchor, in Da.")
    ] = 0.05,
) -> None:
    """Render the exploratory figures from the tables of every configured spectra name."""
    if ions not in ("all", "by") or flank not in ("weaker", "sum"):
        raise typer.BadParameter(f"Got ions={ions!r} and flank={flank!r}.")
    config = load_config(config_path)
    output_dir = here() / config["output_dir"]
    figure_dir = output_dir / "figures" / f"ions_{ions}_{'all_candidates' if all_candidates else 'first_candidates'}"
    figure_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(figure_dir / "figures.log")
    names = list(config["spectra"])
    residues = load_tables(output_dir, names, all_candidates=all_candidates)
    residues["support"] = support_class(residues, ions)
    logger.info("{:,} residues of {} spectra names.", len(residues), len(names))
    plot_support_classes(residues, figure_dir)
    plot_dose_response(residues, ions, flank, figure_dir)
    plot_head_against_decoder(residues, figure_dir)
    plot_error_localisation(residues, figure_dir)
    plot_score_densities(residues, config["regimes"], figure_dir)
    plot_calibration(residues, figure_dir)
    plot_ablation(output_dir, names, example_quantile, figure_dir)
    plot_example_spectrum(residues, config, example_quantile, figure_dir)
    plot_predicted_fragments(residues, output_dir, names, peptdeep_instrument, figure_dir)
    masses = residue_masses(checkpoint_alphabet(Path(config["checkpoint"])))
    first = residues[residues["beam_rank"] == 0]
    plot_gap_ambiguity(gap_table(first, masses, ions, gap_tolerance, gap_resolution), figure_dir)
    plot_sequence_tags(first, figure_dir)
    references = load_named_tables(output_dir, names, "reference_residues.parquet")
    terminal = candidate_terminal_masses(output_dir, names)
    plot_error_blocks(first, references, terminal, masses, ions, figure_dir, anchor_tolerance)
    edits = load_named_tables(output_dir, names, "candidate_edits.parquet")
    plot_candidate_edits(edits, first, ions, figure_dir)
    plot_phospho_moves(edits, first, ions, figure_dir)
    plot_swap_evidence(edits, figure_dir)
    ablation = load_named_tables(output_dir, names, "ablation.parquet")
    plot_peak_scaling(ablation, figure_dir)
    plot_ion_series(ablation, figure_dir)
    plot_baseline_residues(load_named_tables(output_dir, names, "baseline_residues.parquet"), figure_dir)


if __name__ == "__main__":
    app()
