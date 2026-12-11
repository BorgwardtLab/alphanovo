"""Tables and figure helpers shared by the figures of the per-residue confidence experiment."""

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.figures.colors import BLUE, MUTED, ORANGE, TEAL
from alphanovo.utils.figures.figure import save_figure
from alphanovo.utils.prediction_speclib_writer import CANDIDATE_IDENTITY, SPECTRUM_IDENTITY

FULL_WIDTH_IN = 180 / 25.4
SUPPORT_CLASSES = ("0 of 2", "1 of 2", "2 of 2", "0 of 1", "1 of 1")
SCORES = {"aa_score": "head residue probability", "decoder_probability": "decoder token probability"}
SCORE_COLORS = {"aa_score": TEAL, "decoder_probability": MUTED}
CORRECTNESS = {True: ("right residues", BLUE), False: ("wrong residues", ORANGE)}
Ions = Literal["all", "by"]


def load_tables(output_dir: Path, names: list[str], *, all_candidates: bool) -> pd.DataFrame:
    """Residues of every spectra name with the candidate columns they are stratified by.

    Only first candidates are read unless ``all_candidates``.
    """
    filters = None if all_candidates else [("beam_rank", "==", 0)]
    frames = []
    for name in names:
        residues = pd.read_parquet(output_dir / name / "residues.parquet", filters=filters)
        candidates = pd.read_parquet(
            output_dir / name / "candidates.parquet",
            columns=[*CANDIDATE_IDENTITY, "charge", "calibrated_score", "matches_precursor", "candidate_correct"],
            filters=filters,
        )
        frames.append(
            residues.merge(candidates, on=CANDIDATE_IDENTITY, how="left", validate="many_to_one").assign(spectra=name)
        )
    residues = pd.concat(frames, ignore_index=True)
    residues["decoder_probability"] = np.exp(residues["generating_log_probability"])
    return residues


def load_named_tables(output_dir: Path, names: list[str], filename: str) -> pd.DataFrame:
    """The table ``filename`` of every spectra name, with the name as ``spectra``."""
    return pd.concat(
        [pd.read_parquet(output_dir / name / filename).assign(spectra=name) for name in names], ignore_index=True
    )


def site_columns(ions: Ions) -> tuple[str, str]:
    """Left and right site-intensity columns of the chosen ion types."""
    suffix = "" if ions == "all" else "_by"
    return f"site_left_intensity{suffix}", f"site_right_intensity{suffix}"


def support_class(residues: pd.DataFrame, ions: Ions) -> pd.Categorical:
    """Covered flanking sites out of the sites a residue has: ``k of 2`` inside, ``k of 1`` at a terminus.

    Residues of candidates without annotation, or of one residue, have no class.
    """
    left, right = (residues[column] for column in site_columns(ions))
    sites = left.notna().astype(int) + right.notna().astype(int)
    covered = (left > 0).astype(int) + (right > 0).astype(int)
    labels = np.where(sites > 0, covered.astype(str) + " of " + sites.astype(str), None)
    return pd.Categorical(labels, categories=SUPPORT_CLASSES, ordered=True)


def mean_intervals(frame: pd.DataFrame, by: str | list[str], value: str) -> pd.DataFrame:
    """Mean of ``value`` per group of ``by`` with a normal 95% interval of the mean and the group size."""
    table = frame.groupby(by)[value].agg(mean="mean", deviation="std", n="size")
    error = 1.96 * table["deviation"] / np.sqrt(table["n"])
    return table.assign(low=table["mean"] - error, high=table["mean"] + error).drop(columns="deviation")


def within_group_spearman(frame: pd.DataFrame, keys: list[str], x: str, y: str) -> pd.Series:
    """Spearman correlation of ``x`` and ``y`` within every group of ``keys``; NaN where either is constant."""
    groups = [frame[key] for key in keys]
    ranks = frame[[x, y]].groupby(groups).rank()
    centred = ranks - ranks.groupby(groups).transform("mean")
    covariance = (centred[x] * centred[y]).groupby(groups).sum()
    scale = np.sqrt((centred[x] ** 2).groupby(groups).sum() * (centred[y] ** 2).groupby(groups).sum())
    return (covariance / scale.where(scale > 0)).rename("rho")


def lowest_scores_wrong(residues: pd.DataFrame, score: str, k: int) -> pd.DataFrame:
    """Per candidate: whether any of its ``k`` lowest-scoring residues is wrong, and that chance at random.

    Parameters
    ----------
    residues : pd.DataFrame
        Residues of candidates holding at least one right and one wrong residue, with ``residue_correct``.
    score : str
        Column ranking the residues, lowest first.
    k : int
        Residues taken per candidate.

    Returns
    -------
    pd.DataFrame
        ``observed`` and ``random`` per candidate, where ``random`` is the chance that ``k`` residues drawn
        without replacement include a wrong one.
    """
    ranked = residues.sort_values([*CANDIDATE_IDENTITY, score], kind="stable")
    lowest = ranked.groupby(CANDIDATE_IDENTITY, sort=False).head(k)
    observed = (~lowest["residue_correct"].astype(bool)).groupby([lowest[c] for c in CANDIDATE_IDENTITY]).any()
    counts = residues.groupby(CANDIDATE_IDENTITY)["residue_correct"].agg(n="size", right="sum")
    right, n = counts["right"].to_numpy(dtype=float), counts["n"].to_numpy(dtype=float)
    # P(no wrong residue among k drawn) = prod_{i<k} (right - i) / (n - i).
    none_wrong = np.prod([np.clip((right - i) / (n - i), 0.0, None) for i in range(k)], axis=0)
    return pd.DataFrame({"observed": observed.reindex(counts.index).to_numpy(), "random": 1.0 - none_wrong})


def reliability(scores: np.ndarray, correct: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean score and observed fraction right in equal-width score bins."""
    index = np.minimum((scores * bins).astype(int), bins - 1)
    table = pd.DataFrame({"bin": index, "score": scores, "correct": correct})
    return table.groupby("bin").agg(score=("score", "mean"), observed=("correct", "mean"), n=("correct", "size"))


def spectrum_draws(
    spectrum: np.ndarray, stratum: np.ndarray, resamples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap draws of whole spectra with replacement within each stratum.

    Returns
    -------
    tuple of np.ndarray
        The spectrum code of each row, and per resample how often each spectrum was drawn. Every resample keeps
        each stratum's number of spectra.
    """
    codes, spectra = pd.factorize(spectrum)
    spectrum_stratum = np.empty(len(spectra), dtype=int)
    spectrum_stratum[codes] = pd.factorize(stratum)[0]
    rng = np.random.default_rng(seed)
    draws = np.zeros((resamples, len(spectra)))
    for value in np.unique(spectrum_stratum):
        members = np.flatnonzero(spectrum_stratum == value)
        draws[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=resamples)
    return codes, draws


def sums_by_spectrum(
    codes: np.ndarray, n_spectra: int, column: np.ndarray, n_columns: int, weights: np.ndarray
) -> np.ndarray:
    """Sum ``weights`` per spectrum (rows) and ``column`` index of each row (columns)."""
    cells = np.bincount(codes * n_columns + column, weights=weights, minlength=n_spectra * n_columns)
    return cells.reshape(n_spectra, n_columns)


def histogram_intervals(  # noqa: PLR0913 # scores, labels, clusters, strata, edges and the bootstrap settings
    scores: np.ndarray,
    correct: np.ndarray,
    spectrum: np.ndarray,
    stratum: np.ndarray,
    edges: np.ndarray,
    *,
    resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Right, wrong and all residues per score bin with 95% intervals from resampling spectra within strata.

    Parameters
    ----------
    scores, correct : np.ndarray
        Probability that each residue is right, and whether it is. Scores are clipped to 0 to 1.
    spectrum, stratum : np.ndarray
        Spectrum of each residue and the group of spectra resampled together (``spectrum_draws``).
    edges : np.ndarray
        Increasing bin edges from 0 to 1; a score of 1 falls in the last bin.

    Returns
    -------
    pd.DataFrame
        Per bin its ``left`` edge and, for ``right``, ``wrong`` and ``all``, the count with ``_low`` and ``_high``.
    """
    bins = len(edges) - 1
    index = np.digitize(np.clip(scores, 0.0, 1.0), edges[1:-1])
    codes, draws = spectrum_draws(spectrum, stratum, resamples, seed)
    right = sums_by_spectrum(codes, draws.shape[1], index, bins, correct.astype(float))
    wrong = sums_by_spectrum(codes, draws.shape[1], index, bins, (~correct).astype(float))
    table = {"left": edges[:-1]}
    for name, counts in (("right", right), ("wrong", wrong), ("all", right + wrong)):
        low, high = np.quantile(draws @ counts, [0.025, 0.975], axis=0)
        table |= {name: counts.sum(axis=0), f"{name}_low": low, f"{name}_high": high}
    return pd.DataFrame(table)


def calibration_bins(  # noqa: PLR0913 # scores, labels, clusters, strata, edges and the bootstrap settings
    scores: np.ndarray,
    correct: np.ndarray,
    spectrum: np.ndarray,
    stratum: np.ndarray,
    edges: np.ndarray,
    *,
    resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean score and share of right residues in score bins, with bootstrap intervals of the share.

    Residues of one spectrum share its errors, so the 95% interval of the share comes from resampling whole
    spectra with replacement within each stratum (``spectrum_draws``). Resamples that leave a bin empty do not
    count towards its interval.

    Parameters
    ----------
    scores, correct : np.ndarray
        Probability that each residue is right, and whether it is. Scores are clipped to 0 to 1.
    spectrum : np.ndarray
        Spectrum of each residue, any hashable code.
    stratum : np.ndarray
        Group of each residue's spectrum whose number of spectra every resample keeps, such as the species.
    edges : np.ndarray
        Increasing bin edges within 0 to 1. A score at the last edge falls in the last bin; residues scoring
        outside the edges are left out, while their spectra are still resampled.

    Returns
    -------
    pd.DataFrame
        Per bin holding residues: its ``left`` edge, ``residues``, ``mean_score`` and ``correct_share`` with
        ``low`` and ``high``.

    Example
    -------
    >>> import numpy as np
    >>> from experiments.aa_score_fragment_evidence.figure_helpers import calibration_bins
    >>> scores = np.array([0.1, 0.2, 0.8, 1.0])
    >>> correct = np.array([False, False, True, True])
    >>> edges = np.array([0.0, 0.5, 1.0])
    >>> table = calibration_bins(scores, correct, np.arange(4), np.zeros(4), edges, resamples=10)
    >>> table[["left", "residues", "correct_share"]].to_numpy().tolist()
    [[0.0, 2.0, 0.0], [0.5, 2.0, 1.0]]
    """
    scores = np.clip(scores, 0.0, 1.0)
    bins = len(edges) - 1
    inside = (scores >= edges[0]) & (scores <= edges[-1])
    membership = np.digitize(scores[inside], edges[1:-1])
    codes, draws = spectrum_draws(spectrum, stratum, resamples, seed)
    n_spectra = draws.shape[1]
    residues = sums_by_spectrum(codes[inside], n_spectra, membership, bins, np.ones(len(membership)))
    right = sums_by_spectrum(codes[inside], n_spectra, membership, bins, correct[inside].astype(float))
    score_sum = sums_by_spectrum(codes[inside], n_spectra, membership, bins, scores[inside])
    total = residues.sum(axis=0)
    filled = total > 0
    with np.errstate(invalid="ignore"):
        resampled = (draws @ right[:, filled]) / (draws @ residues[:, filled])
    return pd.DataFrame(
        {
            "left": edges[:-1][filled],
            "residues": total[filled],
            "mean_score": score_sum.sum(axis=0)[filled] / total[filled],
            "correct_share": right.sum(axis=0)[filled] / total[filled],
            "low": np.nanquantile(resampled, 0.025, axis=0),
            "high": np.nanquantile(resampled, 0.975, axis=0),
        }
    )


def error_reliability(  # noqa: PLR0913 # scores, labels, clusters, bins and the bootstrap settings
    scores: np.ndarray,
    correct: np.ndarray,
    spectrum: np.ndarray,
    edges: np.ndarray,
    *,
    n_min: int,
    resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Observed against stated error, ``1 - score``, in bins of the stated error.

    Residues of one spectrum share its errors, so the 95% interval of the observed error comes from a Poisson
    bootstrap over spectra. Bins holding fewer than ``n_min`` residues are dropped.

    Parameters
    ----------
    scores, correct : np.ndarray
        Probability that each residue is right, and whether it is.
    spectrum : np.ndarray
        Spectrum of each residue, any hashable code.
    edges : np.ndarray
        Increasing bin edges of the stated error from 0 to 1; a stated error of 1 falls in the last bin.

    Returns
    -------
    pd.DataFrame
        Per kept bin: its lower edge, mean ``stated`` and ``observed`` error with ``low`` and ``high``, the
        residues ``n``, the wrong residues and the spectra holding them.
    """
    stated = 1.0 - np.clip(scores, 0.0, 1.0)
    wrong = ~correct.astype(bool)
    index = np.digitize(stated, edges[1:-1])
    rng = np.random.default_rng(seed)
    rows = []
    for bin_index in np.unique(index):
        inside = index == bin_index
        if inside.sum() < n_min:
            continue
        codes, _ = pd.factorize(spectrum[inside])
        wrong_per_spectrum = np.bincount(codes, weights=wrong[inside])
        n_per_spectrum = np.bincount(codes).astype(float)
        weights = rng.poisson(1.0, size=(resamples, len(n_per_spectrum))).astype(float)
        resampled = (weights @ wrong_per_spectrum) / (weights @ n_per_spectrum)
        rows.append(
            {
                "edge": edges[bin_index],
                "stated": stated[inside].mean(),
                "observed": wrong[inside].mean(),
                "low": np.nanquantile(resampled, 0.025),
                "high": np.nanquantile(resampled, 0.975),
                "n": int(inside.sum()),
                "wrong": int(wrong[inside].sum()),
                "wrong_spectra": int((wrong_per_spectrum > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def confident_mistakes(residues: pd.DataFrame, score: str, thresholds: tuple[float, ...]) -> pd.DataFrame:
    """Residues scoring at least each threshold: their share, error, and share of all wrong residues.

    ``residues`` holds ``spectra``, ``SPECTRUM_IDENTITY``, ``score`` and boolean ``residue_correct``; rows come per
    spectra name and for all names together (``spectra`` "all").
    """
    rows = []
    for name, group in [("all", residues), *residues.groupby("spectra")]:
        wrong = ~group["residue_correct"].to_numpy(dtype=bool)
        for threshold in thresholds:
            above = group[score].to_numpy() >= threshold
            confident_wrong = group[above & wrong]
            rows.append(
                {
                    "spectra": name,
                    "threshold": threshold,
                    "share_of_residues": above.mean(),
                    "error": wrong[above].mean() if above.any() else np.nan,
                    "wrong": len(confident_wrong),
                    "wrong_spectra": confident_wrong.groupby(["spectra", *SPECTRUM_IDENTITY]).ngroups,
                    "share_of_wrong": len(confident_wrong) / wrong.sum() if wrong.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def precision_retained(scores: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of residues retained and their precision when keeping the highest scores first."""
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(correct[order])
    retained = np.arange(1, len(order) + 1)
    return retained / len(order), hits / retained


def draw_mean_line(ax: plt.Axes, table: pd.DataFrame, color: str, label: str, *, linestyle: str = "-") -> None:
    """Means of ``mean_intervals`` with their 95% intervals."""
    ax.errorbar(
        table.index,
        table["mean"],
        yerr=[table["mean"] - table["low"], table["high"] - table["mean"]],
        color=color,
        linestyle=linestyle,
        marker="o",
        markersize=2,
        capsize=1.5,
        label=label,
    )


def save(fig: plt.Figure, figure_dir: Path, name: str) -> None:
    """Write the figure as PNG and PDF."""
    for suffix in ("png", "pdf"):
        save_figure(fig, f"{name}.{suffix}", figure_dir)
    plt.close(fig)
    logger.info("Wrote {}", figure_dir / f"{name}.png")


def checkpoint_alphabet(path: Path) -> Alphabet:
    """Vocabulary and residue masses of the checkpoint at ``path``, read without loading its weights."""
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    return Alphabet.from_checkpoint(checkpoint, path)


def residue_masses(alphabet: Alphabet) -> dict[str, float]:
    """Mass of every residue token, keyed as the residue tables name residues."""
    return {
        alphabet.idx_to_tok[index]: alphabet.idx_to_mass[index]
        for index in range(alphabet.vocab_size)
        if index not in alphabet.special_indices | alphabet.unmapped_modification_indices
    }
