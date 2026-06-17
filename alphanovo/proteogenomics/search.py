"""Aho-Corasick search of de novo peptides against translated ORFs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import ahocorasick

from alphanovo.proteogenomics.orf import Orf

_TAB = str.maketrans("I", "L")


def normalize_il(seq: str) -> str:
    """Normalize isoleucine to leucine (``I -> L``) for I/L-agnostic matching."""
    return seq.translate(_TAB)


@dataclass(frozen=True)
class Hit:
    peptide: str
    orf: Orf
    aa_start: int


class PeptideSearcher:
    """Aho-Corasick matcher for a fixed set of I/L-normalized peptides."""

    def __init__(self, peptides: set[str]) -> None:
        self._auto = ahocorasick.Automaton()
        for pep in peptides:
            self._auto.add_word(normalize_il(pep), normalize_il(pep))
        self._auto.make_automaton()

    def search(self, orfs: Iterable[Orf]) -> list[Hit]:
        hits: list[Hit] = []
        for orf in orfs:
            text = normalize_il(orf.seq)
            for end_idx, pep in self._auto.iter(text):
                start = end_idx - len(pep) + 1
                hits.append(Hit(pep, orf, start))
        return hits


def decoy_class(peptide: str, hits: list[Hit]) -> str:
    """Classify a peptide as target ``"T"``, decoy ``"D"``, or both ``"B"``."""
    t = any(not h.orf.locus.is_decoy for h in hits)
    d = any(h.orf.locus.is_decoy for h in hits)
    if t and d:
        return "B"
    return "T" if t else "D"
