"""Shared estimators, hit classification and panel scoring for entrapment analyses.

The DIA-NN and FragPipe readouts differ only in how a search report is loaded and in the
score that ranks a peptide's identifications; everything from flagging a hit's side to the
Wen et al. estimates of one panel is shared here.
"""

from collections.abc import Sequence
from typing import NamedTuple, TypedDict

import numpy as np
import pandas as pd

from alphanovo.utils.peptides import normalize_peptide_sequence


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


def _percent(numerator: float | np.ndarray, total: float | np.ndarray) -> float | np.ndarray:
    """Express ``numerator / total`` in percent, zero where nothing was discovered.

    Scalar counts give a float. Count arrays, such as bootstrap replicates, give an array.
    """
    if np.ndim(total) == 0:
        return numerator / total * 100 if total else 0.0
    return 100 * np.divide(numerator, total, out=np.zeros(np.shape(total)), where=total > 0)


def lower_bound_fdp(n_target: float | np.ndarray, n_entrapment: float | np.ndarray) -> float | np.ndarray:
    """Calculate the entrapment lower bound on FDP as a percentage.

    This is equation 2 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It can demonstrate failure
    to control FDR but cannot demonstrate successful control.

    Parameters
    ----------
    n_target : int or numpy.ndarray
        Original-target discoveries.
    n_entrapment : int or numpy.ndarray
        Entrapment discoveries.

    Returns
    -------
    float or numpy.ndarray
        Estimated lower bound in percent.
    """
    return _percent(n_entrapment, n_target + n_entrapment)


def combined_fdp(
    n_target: float | np.ndarray, n_entrapment: float | np.ndarray, entrapment_ratio: float
) -> float | np.ndarray:
    """Calculate the combined entrapment FDP upper bound as a percentage.

    This is equation 1 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It estimates FDP in the
    combined original-target and entrapment discovery list.

    Parameters
    ----------
    n_target : int or numpy.ndarray
        Original-target discoveries.
    n_entrapment : int or numpy.ndarray
        Entrapment discoveries.
    entrapment_ratio : float
        Effective entrapment-to-original-target database-size ratio.

    Returns
    -------
    float or numpy.ndarray
        Estimated upper bound in percent.

    Raises
    ------
    ValueError
        If ``entrapment_ratio`` is not positive.

    Example
    -------
    >>> from alphanovo.entrapment.estimators import combined_fdp
    >>> round(combined_fdp(99, 1, 1.0), 3)
    2.0
    """
    if entrapment_ratio <= 0:
        raise ValueError(f"entrapment_ratio must be positive, got {entrapment_ratio}")
    return _percent(n_entrapment * (1 + 1 / entrapment_ratio), n_target + n_entrapment)


def paired_fdp(
    n_target: float | np.ndarray,
    n_entrapment: float | np.ndarray,
    n_entrapment_without_target: float | np.ndarray,
    n_entrapment_over_target: float | np.ndarray,
) -> float | np.ndarray:
    """Calculate the paired entrapment FDP upper bound as a percentage.

    This is equation 4 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It requires a one-to-one
    pairing between original targets and shuffled or reversed entrapments.

    Parameters
    ----------
    n_target : int or numpy.ndarray
        Original-target discoveries.
    n_entrapment : int or numpy.ndarray
        Entrapment discoveries.
    n_entrapment_without_target : int or numpy.ndarray
        Discovered entrapments whose paired target was not discovered.
    n_entrapment_over_target : int or numpy.ndarray
        Discovered entrapments scoring above their discovered paired target.

    Returns
    -------
    float or numpy.ndarray
        Estimated paired upper bound in percent.
    """
    numerator = n_entrapment + n_entrapment_without_target + 2 * n_entrapment_over_target
    return _percent(numerator, n_target + n_entrapment)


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


def panel_sides(receipt: dict, min_length: int, max_length: int | None) -> tuple[set[str], set[str]]:
    """Appended target and entrapment peptides of a panel within the counted length range.

    ``max_length`` is the longest peptide the search can identify: the library's length bound
    when appended entries are searched intact, the digest's when they are digested. Longer
    panel members can never be discovered, so they leave the counted panel and its ratio.
    None leaves the panel unbounded.
    """
    target = {p for p in map(normalize_peptide_sequence, receipt["T_A"]) if _counted(p, min_length, max_length)}
    entrap = {p for p in map(normalize_peptide_sequence, receipt["E_A"]) if _counted(p, min_length, max_length)}
    return target, entrap


def _counted(peptide: str, min_length: int, max_length: int | None) -> bool:
    return len(peptide) >= min_length and (max_length is None or len(peptide) <= max_length)


def panel_pairs(receipt: dict, min_length: int, max_length: int | None) -> list[tuple[str, str]] | None:
    """Target/shuffle pairs of a shuffled panel, or None for a foreign panel.

    A shuffle is an anagram of its target, so one length test covers the pair.
    """
    if "pairs" not in receipt:
        return None
    pairs = [(normalize_peptide_sequence(t), normalize_peptide_sequence(e)) for t, e in receipt["pairs"]]
    return [(t, e) for t, e in pairs if _counted(t, min_length, max_length)]


class PanelDiscoveries(NamedTuple):
    """Which members of one panel each accepted set of hits discovers.

    Columns are accepted sets, such as the thresholds of a sweep. Rows of ``target`` and
    ``entrapment`` are the sorted panel members. ``pairs`` holds the rows of each pair's
    target and entrapment, and ``entrapment_over_target`` marks pairs whose discovered
    entrapment outranks its discovered target.
    """

    ratio: float
    target: np.ndarray
    entrapment: np.ndarray
    pairs: np.ndarray | None
    entrapment_over_target: np.ndarray | None


def _best_scores(
    hits: pd.DataFrame, side: str, panel: set[str], score_column: str, *, higher_is_better: bool
) -> dict[str, float]:
    scores = hits.loc[hits[side]].groupby("peptide")[score_column]
    return {p: v for p, v in (scores.max() if higher_is_better else scores.min()).items() if p in panel}


def panel_discoveries(  # noqa: PLR0913
    accepted_sets: Sequence[pd.DataFrame],
    target_panel: set[str],
    entrap_panel: set[str],
    pairs: list[tuple[str, str]] | None,
    score_column: str,
    *,
    higher_is_better: bool,
) -> PanelDiscoveries:
    """Record which panel members each accepted set discovers.

    Discoveries are distinct appended peptides of the panel side, so a peptide identified at
    several charges or in several spectra is one discovery. The paired estimator ranks each
    peptide by its best score (lowest PEP or highest posterior probability) and counts an
    entrapment that outranks its target.

    Parameters
    ----------
    accepted_sets : sequence of pd.DataFrame
        Outputs of :func:`flag_entrapment_hits`, each restricted to the rows one threshold accepts.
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
    PanelDiscoveries
        Boolean discovery indicators shaped ``(members, accepted sets)``.
    """
    target_members, entrap_members = sorted(target_panel), sorted(entrap_panel)
    pair_rows = None
    if pairs is not None:
        target_row = {peptide: row for row, peptide in enumerate(target_members)}
        entrap_row = {peptide: row for row, peptide in enumerate(entrap_members)}
        outside = [pair for pair in pairs if pair[0] not in target_row or pair[1] not in entrap_row]
        if outside:
            raise ValueError(f"{len(outside)} pairs have a member outside the panel, e.g. {outside[0]}")
        pair_rows = np.array([(target_row[t], entrap_row[e]) for t, e in pairs], dtype=int).reshape(-1, 2)
    target, entrapment, over_target = [], [], []
    for hits in accepted_sets:
        target_score = _best_scores(hits, "is_novel", target_panel, score_column, higher_is_better=higher_is_better)
        entrap_score = _best_scores(hits, "is_entrap", entrap_panel, score_column, higher_is_better=higher_is_better)
        target.append([peptide in target_score for peptide in target_members])
        entrapment.append([peptide in entrap_score for peptide in entrap_members])
        if pairs is not None:
            over_target.append(
                [
                    t in target_score
                    and e in entrap_score
                    and (entrap_score[e] > target_score[t] if higher_is_better else entrap_score[e] < target_score[t])
                    for t, e in pairs
                ]
            )

    def indicators(columns: list[list[bool]], n_members: int) -> np.ndarray:
        return np.array(columns, dtype=bool).reshape(len(accepted_sets), n_members).T

    return PanelDiscoveries(
        ratio=len(entrap_panel) / len(target_panel),
        target=indicators(target, len(target_members)),
        entrapment=indicators(entrapment, len(entrap_members)),
        pairs=pair_rows,
        entrapment_over_target=None if pairs is None else indicators(over_target, len(pairs)),
    )


def weighted_estimates(
    discoveries: PanelDiscoveries, target_weights: np.ndarray, entrapment_weights: np.ndarray
) -> dict[str, np.ndarray]:
    """Count discoveries with member multiplicities and apply the Wen et al. estimators.

    Unit weights give the observed panel; bootstrap multiplicities give one replicate per row.
    A pair counts with the multiplicity of its target.

    Parameters
    ----------
    discoveries : PanelDiscoveries
        Output of :func:`panel_discoveries`.
    target_weights, entrapment_weights : numpy.ndarray
        Multiplicities of the sorted target and entrapment members, shaped
        ``(members,)`` or ``(replicates, members)``.

    Returns
    -------
    dict of str to numpy.ndarray
        Discovery counts and estimates shaped ``(accepted sets,)`` or
        ``(replicates, accepted sets)``. Paired fields are present only with pairs.
    """
    # Floating-point products use BLAS; integer and boolean products do not.
    n_target = target_weights @ discoveries.target.astype(float)
    n_entrap = entrapment_weights @ discoveries.entrapment.astype(float)
    counts = {
        "N_T": n_target,
        "N_E": n_entrap,
        "lower_bound": np.asarray(lower_bound_fdp(n_target, n_entrap)),
        "combined": np.asarray(combined_fdp(n_target, n_entrap, discoveries.ratio)),
    }
    if discoveries.pairs is not None:
        pair_target, pair_entrap = discoveries.pairs.T
        pair_weights = target_weights[..., pair_target]
        without = pair_weights @ (discoveries.entrapment[pair_entrap] & ~discoveries.target[pair_target]).astype(float)
        over = pair_weights @ discoveries.entrapment_over_target.astype(float)
        counts |= {
            "N_E_without_T": without,
            "N_E_over_T": over,
            "paired": np.asarray(paired_fdp(n_target, n_entrap, without, over)),
        }
    return counts


def panel_estimates(discoveries: PanelDiscoveries) -> list[PanelEstimate]:
    """Observed Wen et al. estimates for every accepted set of :func:`panel_discoveries`."""
    counts = weighted_estimates(
        discoveries, np.ones(len(discoveries.target), dtype=int), np.ones(len(discoveries.entrapment), dtype=int)
    )
    paired = discoveries.pairs is not None
    return [
        PanelEstimate(
            r=discoveries.ratio,
            N_T=int(counts["N_T"][column]),
            N_E=int(counts["N_E"][column]),
            lower_bound=float(counts["lower_bound"][column]),
            combined=float(counts["combined"][column]),
            paired=float(counts["paired"][column]) if paired else None,
            N_E_without_T=int(counts["N_E_without_T"][column]) if paired else None,
            N_E_over_T=int(counts["N_E_over_T"][column]) if paired else None,
        )
        for column in range(discoveries.target.shape[1])
    ]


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
        Ratio, discovery counts and the three estimates, counted as in :func:`panel_discoveries`.

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo.entrapment.estimators import estimate_panel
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
    discoveries = panel_discoveries(
        [hits], target_panel, entrap_panel, pairs, score_column, higher_is_better=higher_is_better
    )
    return panel_estimates(discoveries)[0]
