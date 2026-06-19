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

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import ahocorasick

from alphanovo.proteogenomics.orf import Orf
from alphanovo.utils.anchor_bag_matcher import normalize_il
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants

__all__ = ["Hit", "PeptideSearcher", "decoy_class", "normalize_il"]


def normalized_swaps() -> list[tuple[str, str]]:
    """The full di-AA mass-equivalent swap table with both fragments I/L-collapsed."""
    return [(normalize_il(o), normalize_il(r)) for o, r in build_swap_table()]


def bag_variants(bag: Counter, swaps: list[tuple[str, str]]) -> list[Counter]:
    """Bag multiset plus every single-substitution mass-equivalent multiset.

    A swap ``(orig, repl)`` applies when ``Counter(orig)`` is a sub-multiset of ``bag``;
    the variant is ``bag - Counter(orig) + Counter(repl)``. Single substitution per bag
    bounds the fan-out; the identity is always included first.
    """
    variants: list[Counter] = [bag]
    for orig, repl in swaps:
        need = Counter(orig)
        if all(bag[a] >= n for a, n in need.items()):
            v = bag.copy()
            v.subtract(need)
            v += Counter(repl)
            variants.append(+v)  # drop zero/negative counts
    return variants


def verify_pattern(elements: list[str | Counter], seq: str, start: int, swaps: list[tuple[str, str]]) -> int | None:
    """End index of the first full match of ``elements`` at ``start`` in ``seq`` (I/L-normalized).

    Anchors match exactly; bags match a contiguous window whose multiset equals the bag's
    multiset or a single-substitution mass-equivalent (variable length). Backtracks across
    bag length choices because a later anchor can rule out a greedy bag read.
    """
    if not elements:
        return start
    elem, rest = elements[0], elements[1:]
    if isinstance(elem, str):
        end = start + len(elem)
        if end <= len(seq) and seq[start:end] == elem:
            return verify_pattern(rest, seq, end, swaps)
        return None
    for variant in bag_variants(elem, swaps):
        end = start + sum(variant.values())
        if end <= len(seq) and Counter(seq[start:end]) == variant:
            resolved = verify_pattern(rest, seq, end, swaps)
            if resolved is not None:
                return resolved
    return None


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
