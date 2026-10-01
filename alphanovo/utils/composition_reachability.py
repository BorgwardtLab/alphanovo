"""Exact, depth-free reachability for the package's sequence rewrite relation.

Adjacent permutations in ``build_swap_table`` make the count-vector quotient
exact, not a mass-only approximation. Positive nominal mass bounds its graph.
"""

import math
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from alphanovo.utils.mass_equivalent import AA_MASS, build_swap_table
from alphanovo.utils.peptides import normalize_peptide_sequence


@dataclass(frozen=True)
class ReachabilityResult:
    """A complete decision or an explicitly interrupted graph traversal."""

    status: str
    visited_states: int
    rules: tuple[tuple[str, str], ...] = ()
    reason: str = ""


class CompositionReachability:
    """Search the current package rewrite graph without a substitution cap.

    Parameters
    ----------
    allow_deamidation : bool
        Permit the package's directional D/E to N/Q transformations. Callers
        must additionally validate the corresponding final chemical forms.
    """

    def __init__(self, *, allow_deamidation: bool = False):
        self.alphabet = tuple(sorted(set(AA_MASS) - {"L"}))
        self.nominal = tuple(round(AA_MASS[aa]) for aa in self.alphabet)
        table = build_swap_table()
        for a in self.alphabet:
            for b in self.alphabet:
                if a != b and b + a not in table.get(a + b, ()):
                    raise ValueError("Package no longer supports the exact composition quotient")
        rules = {}
        for original, replacements in sorted(table.items()):
            for replacement in replacements:
                directional = (original, replacement) in {("D", "N"), ("E", "Q")}
                if directional and not allow_deamidation:
                    continue
                left, right = self.composition(original), self.composition(replacement)
                if left == right:
                    continue
                before, after = self.nominal_mass(left), self.nominal_mass(right)
                if after > before or (not directional and after != before):
                    raise ValueError("Package rules do not preserve the positive nominal-mass bound")
                rules.setdefault((left, right), (original, replacement))
        self.rules = tuple((left, right, label) for (left, right), label in sorted(rules.items()))
        self.allow_deamidation = allow_deamidation

    def composition(self, sequence: str) -> tuple[int, ...]:
        """Return a validated I/L-normalized residue-count vector."""
        normalized = normalize_peptide_sequence(sequence)
        if not normalized or set(normalized) - set(self.alphabet):
            raise ValueError("Rewrite inputs must be nonempty standard-amino-acid sequences")
        counts = Counter(normalized)
        return tuple(counts[aa] for aa in self.alphabet)

    def nominal_mass(self, state: tuple[int, ...]) -> int:
        """Return the positive integer graph invariant (or directed bound)."""
        return sum(n * mass for n, mass in zip(state, self.nominal, strict=True))

    def _neighbors(
        self, state: tuple[int, ...], seen: dict, bound: int, *, reverse: bool
    ) -> Iterator[tuple[tuple[int, ...], tuple[str, str]]]:
        for left, right, label in self.rules:
            consumed, produced = (right, left) if reverse else (left, right)
            if any(n < needed for n, needed in zip(state, consumed, strict=True)):
                continue
            neighbor = tuple(n - a + b for n, a, b in zip(state, consumed, produced, strict=True))
            if neighbor not in seen and self.nominal_mass(neighbor) <= bound:
                yield neighbor, label

    @staticmethod
    def _trace_rules(state: tuple[int, ...], predecessors: dict) -> list[tuple[str, str]]:
        rules = []
        while predecessors[state] is not None:
            state, step = predecessors[state]
            rules.append(step)
        return rules

    def compare(self, source: str, target: str, *, deadline: float | None = None) -> ReachabilityResult:
        """Decide directed rewrite reachability by bidirectional exhaustive BFS.

        Parameters
        ----------
        source, target : str
            Standard residue strings; intermediate states are not filtered by
            final fragment, precursor, or peptide-length constraints.
        deadline : float | None
            Absolute ``time.monotonic()`` deadline. Interrupted traversals are
            incomplete, never negative. None imposes no runtime limit.
        """
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("Deadline must be finite")
        start, finish = self.composition(source), self.composition(target)
        bound = self.nominal_mass(start)
        if self.nominal_mass(finish) > bound or (not self.allow_deamidation and self.nominal_mass(finish) != bound):
            return ReachabilityResult("complete_no_hit", 0, reason="nominal_mass_invariant")
        if start == finish:
            return ReachabilityResult("complete_hit", 1)
        forward, backward = {start: None}, {finish: None}
        front, back = {start}, {finish}
        while front and back:
            reverse = len(back) < len(front)
            current = back if reverse else front
            own, other = (backward, forward) if reverse else (forward, backward)
            following = set()
            for state in sorted(current):
                if deadline is not None and time.monotonic() >= deadline:
                    return ReachabilityResult("incomplete", len(forward) + len(backward), reason="deadline")
                for neighbor, label in self._neighbors(state, own, bound, reverse=reverse):
                    own[neighbor] = (state, label)
                    if neighbor in other:
                        prefix = self._trace_rules(neighbor, forward)
                        suffix = self._trace_rules(neighbor, backward)
                        return ReachabilityResult(
                            "complete_hit", len(forward) + len(backward), tuple(reversed(prefix)) + tuple(suffix)
                        )
                    following.add(neighbor)
            if reverse:
                back = following
            else:
                front = following
        return ReachabilityResult("complete_no_hit", len(forward) + len(backward), reason="component_exhausted")
