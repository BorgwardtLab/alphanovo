"""Deterministic support-set selection."""

from dataclasses import dataclass

from alphanovo.fasta import MatchCandidate
from alphanovo.tto.matching import ProjectedLabel


@dataclass(frozen=True)
class SupportCandidate:
    """One resolved top-beam pseudo-label candidate."""

    spec_idx: int
    score: float
    match: MatchCandidate
    label: ProjectedLabel


def select_support(
    candidates: list[SupportCandidate],
    *,
    score_threshold: float = 0.9,
    max_spectra_per_peptide: int = 5,
) -> list[SupportCandidate]:
    """Select top beam per spectrum and deterministically cap resolved peptides."""
    eligible = [candidate for candidate in candidates if candidate.score >= score_threshold]
    ordered = sorted(
        eligible,
        key=lambda candidate: (-candidate.score, candidate.spec_idx, candidate.match.reference),
    )
    top_by_spectrum: dict[int, SupportCandidate] = {}
    for candidate in ordered:
        top_by_spectrum.setdefault(candidate.spec_idx, candidate)

    counts: dict[str, int] = {}
    selected: list[SupportCandidate] = []
    for candidate in top_by_spectrum.values():
        reference = candidate.match.reference
        if counts.get(reference, 0) >= max_spectra_per_peptide:
            continue
        selected.append(candidate)
        counts[reference] = counts.get(reference, 0) + 1
    return selected
