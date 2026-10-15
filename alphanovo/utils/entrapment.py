"""Shared estimators, hit classification and panel scoring for entrapment analyses.

The DIA-NN and FragPipe readouts differ only in how a search report is loaded and in the
score that ranks a peptide's identifications; everything from flagging a hit's side to the
Wen et al. estimates of one panel is shared here.
"""

import math
from typing import TypedDict

import pandas as pd

from alphanovo.utils.peptides import normalize_peptide_sequence

ACCEPT_PROBABILITY = 0.99
REPORTED_PSM_ACCEPTANCE = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "unit": "accepted target PSM before peptide deduplication",
    "apply_to": "all search arms and target assignment classes",
}


def passes_percolator_probability(probability: str | float) -> bool:
    """Require the reported accepted-PSM probability used by DDA entrapment.

    Parameters
    ----------
    probability : str or float
        ``Probability`` from the independently filtered Philosopher PSM report.

    Returns
    -------
    bool
        Whether the reported probability meets the inclusive acceptance threshold.

    Raises
    ------
    ValueError
        If the reported probability is missing, nonfinite or outside its domain.
    """
    value = float(probability)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid reported Percolator probability: {probability!r}")
    return value >= ACCEPT_PROBABILITY


def classify_entrapment_proteins(
    protein_ids: str,
    target_marker: str = "alphanovo",
    entrapment_marker: str = "entrap",
) -> tuple[bool, bool, bool]:
    """Classify a semicolon-delimited protein assignment.

    Parameters
    ----------
    protein_ids : str
        Protein identifiers assigned to one discovery.
    target_marker : str, optional
        Substring identifying an appended target record.
    entrapment_marker : str, optional
        Substring identifying an entrapment record.

    Returns
    -------
    tuple[bool, bool, bool]
        Whether the assignment contains an entrapment, appended target, and
        original-reference protein, respectively.
    """
    accessions = str(protein_ids).split(";")
    return (
        any(entrapment_marker in accession for accession in accessions),
        any(target_marker in accession for accession in accessions),
        any(
            accession and entrapment_marker not in accession and target_marker not in accession
            for accession in accessions
        ),
    )


def lower_bound_fdp(n_target: int, n_entrapment: int) -> float:
    """Calculate the entrapment lower bound on FDP as a percentage.

    This is equation 2 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It can demonstrate failure
    to control FDR but cannot demonstrate successful control.

    Parameters
    ----------
    n_target : int
        Original-target discoveries.
    n_entrapment : int
        Entrapment discoveries.

    Returns
    -------
    float
        Estimated lower bound in percent.
    """
    total = n_target + n_entrapment
    return n_entrapment / total * 100 if total else 0.0


def combined_fdp(n_target: int, n_entrapment: int, entrapment_ratio: float) -> float:
    """Calculate the combined entrapment FDP upper bound as a percentage.

    This is equation 1 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It estimates FDP in the
    combined original-target and entrapment discovery list.

    Parameters
    ----------
    n_target : int
        Original-target discoveries.
    n_entrapment : int
        Entrapment discoveries.
    entrapment_ratio : float
        Effective entrapment-to-original-target database-size ratio.

    Returns
    -------
    float
        Estimated upper bound in percent.

    Raises
    ------
    ValueError
        If ``entrapment_ratio`` is not positive.

    Example
    -------
    >>> from alphanovo.utils.entrapment import combined_fdp
    >>> round(combined_fdp(99, 1, 1.0), 3)
    2.0
    """
    if entrapment_ratio <= 0:
        raise ValueError(f"entrapment_ratio must be positive, got {entrapment_ratio}")
    total = n_target + n_entrapment
    return n_entrapment * (1 + 1 / entrapment_ratio) / total * 100 if total else 0.0


def paired_fdp(
    n_target: int,
    n_entrapment: int,
    n_entrapment_without_target: int,
    n_entrapment_over_target: int,
) -> float:
    """Calculate the paired entrapment FDP upper bound as a percentage.

    This is equation 4 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It requires a one-to-one
    pairing between original targets and shuffled or reversed entrapments.

    Parameters
    ----------
    n_target : int
        Original-target discoveries.
    n_entrapment : int
        Entrapment discoveries.
    n_entrapment_without_target : int
        Discovered entrapments whose paired target was not discovered.
    n_entrapment_over_target : int
        Discovered entrapments scoring above their discovered paired target.

    Returns
    -------
    float
        Estimated paired upper bound in percent.
    """
    total = n_target + n_entrapment
    numerator = n_entrapment + n_entrapment_without_target + 2 * n_entrapment_over_target
    return numerator / total * 100 if total else 0.0


class PanelEstimate(TypedDict):
    """Wen et al. estimates of one panel at one threshold; the paired fields are None without pairs."""

    r: float
    N_T: int
    N_E: int
    lower_bound: float
    combined: float
    paired: float | None
    N_E_without_T: int | None
    N_E_over_T: int | None


def flag_entrapment_hits(
    frame: pd.DataFrame, protein_ids: pd.Series, sequences: pd.Series, min_length: int
) -> pd.DataFrame:
    """Keep the hits on appended or entrapment entries and flag their side.

    Rows whose protein assignment also names a reference protein are dropped: such a
    peptide is explained by the reference proteome and says nothing about the extension.

    Parameters
    ----------
    frame : pd.DataFrame
        Search report rows.
    protein_ids : pd.Series
        Semicolon-delimited protein assignment per row.
    sequences : pd.Series
        Stripped peptide sequence per row.
    min_length : int
        Shortest peptide counted.

    Returns
    -------
    pd.DataFrame
        The retained rows with ``is_entrap``, ``is_novel``, ``is_reference`` and the
        I/L-normalized ``peptide``.
    """
    frame = frame[sequences.str.len() >= min_length]
    sides = protein_ids.loc[frame.index].map(classify_entrapment_proteins)
    frame = frame.assign(
        is_entrap=[side[0] for side in sides],
        is_novel=[side[1] for side in sides],
        is_reference=[side[2] for side in sides],
        peptide=sequences.loc[frame.index].map(normalize_peptide_sequence),
    )
    return frame[(frame.is_entrap | frame.is_novel) & ~frame.is_reference]


def panel_sides(receipt: dict, min_length: int) -> tuple[set[str], set[str]]:
    """Appended target and entrapment peptides of a panel, normalized and at least ``min_length`` long."""
    target = {p for p in map(normalize_peptide_sequence, receipt["T_A"]) if len(p) >= min_length}
    entrap = {p for p in map(normalize_peptide_sequence, receipt["E_A"]) if len(p) >= min_length}
    return target, entrap


def panel_pairs(receipt: dict, min_length: int) -> list[tuple[str, str]] | None:
    """Target/shuffle pairs of a shuffled panel, or None for a foreign panel.

    A shuffle is an anagram of its target, so one length test covers the pair.
    """
    if "pairs" not in receipt:
        return None
    pairs = [(normalize_peptide_sequence(t), normalize_peptide_sequence(e)) for t, e in receipt["pairs"]]
    return [(t, e) for t, e in pairs if len(t) >= min_length]


def estimate_panel(  # noqa: PLR0913
    hits: pd.DataFrame,
    target_panel: set[str],
    entrap_panel: set[str],
    pairs: list[tuple[str, str]] | None,
    score_column: str,
    *,
    higher_is_better: bool,
) -> PanelEstimate:
    """Wen et al. estimates for one panel from the hits accepted at one threshold.

    Discoveries are distinct appended peptides of the panel side, so a peptide identified at
    several charges or in several spectra is one discovery. The paired estimator ranks each
    peptide by its best score (lowest PEP or highest posterior probability) and counts an
    entrapment that outranks its target.

    Parameters
    ----------
    hits : pd.DataFrame
        Output of :func:`flag_entrapment_hits` restricted to the accepted rows.
    target_panel, entrap_panel : set[str]
        Output of :func:`panel_sides`.
    pairs : list[tuple[str, str]] | None
        Output of :func:`panel_pairs`; None disables the paired estimator.
    score_column : str
        Column ranking identifications of one peptide.
    higher_is_better : bool
        Whether a larger score is the better identification.

    Returns
    -------
    PanelEstimate
        Ratio, discovery counts and the three estimates.

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo.utils.entrapment import estimate_panel
    >>> hits = pd.DataFrame(
    ...     {
    ...         "peptide": ["AAAAAAAAAK", "KAAAAAAAAA", "CCCCCCCCCK"],
    ...         "is_novel": [True, False, True],
    ...         "is_entrap": [False, True, False],
    ...         "PEP": [0.001, 0.0005, 0.002],
    ...     }
    ... )
    >>> pairs = [("AAAAAAAAAK", "KAAAAAAAAA"), ("CCCCCCCCCK", "KCCCCCCCCC")]
    >>> row = estimate_panel(
    ...     hits, {"AAAAAAAAAK", "CCCCCCCCCK"}, {"KAAAAAAAAA", "KCCCCCCCCC"}, pairs, "PEP", higher_is_better=False
    ... )
    >>> row["N_T"], row["N_E"], row["N_E_over_T"], round(row["paired"], 1)
    (2, 1, 1, 100.0)
    """
    ratio = len(entrap_panel) / len(target_panel)

    def best_scores(side: str, panel: set[str]) -> dict[str, float]:
        scores = hits.loc[hits[side]].groupby("peptide")[score_column]
        return {p: v for p, v in (scores.max() if higher_is_better else scores.min()).items() if p in panel}

    target_score = best_scores("is_novel", target_panel)
    entrap_score = best_scores("is_entrap", entrap_panel)
    n_target, n_entrap = len(target_score), len(entrap_score)
    without_target = over_target = paired = None
    if pairs is not None:
        without_target = over_target = 0
        for target_peptide, entrap_peptide in pairs:
            if entrap_peptide not in entrap_score:
                continue
            if target_peptide not in target_score:
                without_target += 1
            else:
                entrap, target = entrap_score[entrap_peptide], target_score[target_peptide]
                over_target += int(entrap > target if higher_is_better else entrap < target)
        paired = paired_fdp(n_target, n_entrap, without_target, over_target)
    return {
        "r": ratio,
        "N_T": n_target,
        "N_E": n_entrap,
        "lower_bound": lower_bound_fdp(n_target, n_entrap),
        "combined": combined_fdp(n_target, n_entrap, ratio),
        "paired": paired,
        "N_E_without_T": without_target,
        "N_E_over_T": over_target,
    }
