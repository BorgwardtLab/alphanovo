"""Aho-Corasick search of de novo peptides against translated ORFs.

Isobaric matching reuses the package's equivalence definitions as the source of truth:
``alphanovo.utils.anchor_bag_matcher.normalize_il`` (I/L collapse, canonical residue ``I``)
and ``alphanovo.utils.mass_equivalent`` (mass-equivalent substitutions, e.g. ``N<->GG``,
``Q<->AG``). Each de novo peptide is expanded to its normalized form plus all single
mass-equivalent variants; every variant key maps back to the original peptide. Because a
variant can differ in length from the peptide, each hit records ``match_len`` (the number of
residues actually matched in the ORF) so coordinate resolution uses the matched span.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import ahocorasick

from alphanovo.proteogenomics.orf import Orf
from alphanovo.utils.anchor_bag_matcher import normalize_il
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants

__all__ = ["Hit", "PeptideSearcher", "decoy_class", "normalize_il"]


@dataclass(frozen=True)
class Hit:
    peptide: str
    orf: Orf
    aa_start: int
    match_len: int | None = None  # residues matched in the ORF; None means len(peptide)

    def matched_len(self) -> int:
        """Number of ORF residues this hit spans (the matched variant's length)."""
        return self.match_len if self.match_len is not None else len(self.peptide)


class PeptideSearcher:
    """Aho-Corasick matcher with package-sourced isobaric expansion.

    Parameters
    ----------
    peptides : set[str]
        De novo peptides (already I/L-normalized by the caller is fine; they are
        re-normalized here for safety).
    isobaric : bool, optional
        Expand each peptide to its mass-equivalent variants (default ``True``).
    """

    def __init__(self, peptides: set[str], *, isobaric: bool = True) -> None:
        swaps = build_swap_table() if isobaric else []
        keymap: dict[str, set[str]] = {}
        for pep in peptides:
            norm = normalize_il(pep)
            keys = {norm}
            if isobaric:
                keys |= {normalize_il(v) for v in generate_variants(norm, swaps)}
            for k in keys:
                keymap.setdefault(k, set()).add(pep)
        self._auto = ahocorasick.Automaton()
        for k, peps in keymap.items():
            self._auto.add_word(k, (len(k), tuple(sorted(peps))))
        self._auto.make_automaton()

    def search(self, orfs: Iterable[Orf]) -> list[Hit]:
        hits: list[Hit] = []
        for orf in orfs:
            text = normalize_il(orf.seq)
            for end_idx, (klen, peps) in self._auto.iter(text):
                start = end_idx - klen + 1
                hits.extend(Hit(pep, orf, start, klen) for pep in peps)
        return hits


def decoy_class(peptide: str, hits: list[Hit]) -> str:
    """Classify a peptide as target ``"T"``, decoy ``"D"``, or both ``"B"``."""
    t = any(not h.orf.locus.is_decoy for h in hits)
    d = any(h.orf.locus.is_decoy for h in hits)
    if t and d:
        return "B"
    return "T" if t else "D"
