"""Tests for mass-based anchor-bag matching.

The oracle test is the important one: it compares the bounded-bisection matcher
against an exhaustive scan over every window length on small random proteomes, so
the search bounds and the tolerance handling are checked against brute force
rather than against themselves.
"""

import random
from collections import Counter

import numpy as np
import pytest

from alphanovo.utils.anchor_bag_matcher import anchor_bag_search, normalize_il, parse_pattern
from alphanovo.utils.mass_bag_matcher import (
    HEAVIEST,
    LIGHTEST,
    SENTINEL_MASS,
    build_mass_proteome,
    mass_bag_search,
    prepare_mass_pattern,
    residue_mass_table,
)
from alphanovo.utils.mass_equivalent import AA_MASS, MASS_TOL

RESIDUES = "GAVIPFWMSTCYHDENQKR"


@pytest.fixture
def toy() -> dict[str, str]:
    return {"P1": "YYPEPNTIDERWW", "P2": "GGGGPEPQTIDEACKRR"}


def _brute_force(fasta: dict[str, str], pattern: str) -> set[str]:
    """Every protein matching ``pattern`` under mass bags, by exhaustive scan."""
    elements = parse_pattern(pattern, normalize_il)
    found: set[str] = set()
    for protein, raw in fasta.items():
        sequence = normalize_il(raw)
        for start in range(len(sequence) + 1):
            if _matches_from(elements, sequence, start):
                found.add(protein)
                break
    return found


def _matches_from(elements: list, sequence: str, start: int) -> bool:
    """Try every window length for each bag; no bounds, no bisection."""
    if not elements:
        return False
    head, *rest = elements
    if isinstance(head, str):
        if not sequence.startswith(head, start):
            return False
        return _matches_from(rest, sequence, start + len(head)) if rest else True
    target = sum(AA_MASS[residue] for residue in head.elements())
    for end in range(start, len(sequence) + 1):
        mass = sum(AA_MASS[residue] for residue in sequence[start:end] if residue in AA_MASS)
        if any(residue not in AA_MASS for residue in sequence[start:end]):
            continue
        if abs(mass - target) <= MASS_TOL and (_matches_from(rest, sequence, end) if rest else True):
            return True
        if mass > target + MASS_TOL:
            break
    return False


class TestInvariants:
    """The properties the bounded search relies on."""

    def test_cumulative_mass_is_strictly_increasing(self, toy):
        cummass = build_mass_proteome(toy).cummass
        assert np.all(np.diff(cummass) > 0)

    def test_tolerance_is_below_half_the_lightest_residue(self):
        """Guarantees at most one window length per start can be in tolerance."""
        assert 2 * MASS_TOL < LIGHTEST

    def test_bounds_bracket_every_real_residue(self):
        assert pytest.approx(min(AA_MASS.values()), abs=1e-5) == LIGHTEST
        assert pytest.approx(max(AA_MASS.values()), abs=1e-5) == HEAVIEST

    def test_separator_and_unknown_residues_carry_the_sentinel(self):
        table = residue_mass_table()
        assert table[ord("|")] == SENTINEL_MASS
        assert table[ord("X")] == SENTINEL_MASS
        assert table[ord("G")] == pytest.approx(AA_MASS["G"])

    def test_sentinel_outweighs_any_bag_a_peptide_could_carry(self):
        """Otherwise a window containing a separator could satisfy a heavy bag."""
        longest_conceivable_bag = 200
        assert longest_conceivable_bag * HEAVIEST < SENTINEL_MASS

    def test_sentinel_is_small_enough_to_preserve_tolerance(self):
        """The sentinel dominates cummass, so an oversized one destroys precision."""
        separators, residues = 102_572, 41_947_820
        largest = separators * SENTINEL_MASS + residues * HEAVIEST
        window_mass_error = 2 * np.spacing(largest)
        assert window_mass_error < MASS_TOL / 100

    def test_protein_starts_follow_the_separators(self, toy):
        mp = build_mass_proteome(toy)
        assert mp.protein_starts.tolist() == [0, len(toy["P1"]) + 1]


class TestMatching:
    def test_composition_equal_bag_matches(self, toy):
        assert mass_bag_search(["PEP[NT]IDER"], toy, find_any=True)[1]

    @pytest.mark.parametrize(
        ("pattern", "protein"),
        [("PEP[GG]TIDER", "P1"), ("PEP[AG]TIDEACK", "P2"), ("PEP[KGG]TIDER", None)],
    )
    def test_mass_equal_decompositions_match(self, toy, pattern, protein):
        hits = mass_bag_search([pattern], toy, find_any=True)[1]
        assert (pattern in hits) == (protein is not None)
        if protein:
            assert hits[pattern] == {protein}

    def test_permutations_of_a_bag_all_match(self, toy):
        for bag in ("[NT]", "[TN]"):
            assert mass_bag_search([f"PEP{bag}IDER"], toy, find_any=True)[1]

    def test_wrong_mass_is_rejected(self, toy):
        assert mass_bag_search(["PEP[WW]TIDER"], toy, find_any=True)[0] == {"PEP[WW]TIDER"}

    def test_bag_cannot_span_a_protein_boundary(self):
        split = {"P1": "AAAAAAPEPTID", "P2": "ERWWWWWW"}
        assert mass_bag_search(["PEPTID[ER]WWWW"], split, find_any=True)[0]

    def test_boundary_guard_does_not_rely_on_the_sentinel_mass(self, monkeypatch):
        """With a residue-sized sentinel the spanning window is mass-plausible."""
        monkeypatch.setattr("alphanovo.utils.mass_bag_matcher.SENTINEL_MASS", AA_MASS["G"])
        split = {"P1": "AAAAAAPEPTID", "P2": "ERWWWWWW"}
        for bag in ("[ER]", "[GER]", "[EGR]"):
            assert mass_bag_search([f"PEPTID{bag}WWWW"], split, find_any=True)[0], bag

    def test_a_rejected_spanning_span_does_not_mask_a_later_real_match(self):
        """Containment is applied before find_any truncates to one candidate."""
        fasta = {"P1": "AAAAPEPTID", "P2": "ERAAAAAAAAPEPTIDERWWWW"}
        hits = mass_bag_search(["PEPTID[ER]WWWW"], fasta, find_any=True)[1]
        assert hits.get("PEPTID[ER]WWWW") == {"P2"}

    def test_bag_cannot_span_an_unknown_residue(self):
        fasta = {"P1": "YYPEPXTIDERWW"}
        assert mass_bag_search(["PEP[GG]TIDER"], fasta, find_any=True)[0]

    def test_bag_with_undefined_mass_is_refused(self):
        """Special tokens leak into bags as e.g. [<>akms]; their mass is undefined."""
        assert prepare_mass_pattern(parse_pattern("[<>akms]FLSTLEHHL", normalize_il)) is None

    def test_find_any_returns_the_first_match_in_proteome_order(self):
        fasta = {"P1": "PEPNTIDER" + "X" * 5 + "PEPNTIDER", "P2": "PEPNTIDER"}
        matches = mass_bag_search(["PEP[NT]IDER"], fasta, find_any=True)
        assert matches[1]["PEP[NT]IDER"] == {"P1"}

    def test_find_any_survives_chunk_boundaries(self):
        """The only match sits past the first chunk, so early exit must not stop short."""
        from alphanovo.utils.mass_bag_matcher import FIND_ANY_CHUNK  # noqa: PLC0415

        filler = "A" * (FIND_ANY_CHUNK + 50)
        fasta = {"P1": filler + "PEPNTIDER"}
        assert mass_bag_search(["PEP[NT]IDER"], fasta, find_any=True)[1]


class TestAgainstCompositionMatching:
    def test_every_composition_match_is_also_a_mass_match(self, toy):
        patterns = ["PEP[NT]IDER", "PEPNTIDER", "PEP[TN]IDER", "PEP[GG]TIDER", "PEP[WW]TIDER"]
        composition = set(anchor_bag_search(patterns, toy, find_any=True)[1])
        mass = set(mass_bag_search(patterns, toy, find_any=True)[1])
        assert composition <= mass


class TestAgainstBruteForce:
    @pytest.mark.parametrize("seed", range(12))
    def test_matches_exhaustive_scan_on_random_data(self, seed):
        rng = random.Random(seed)  # noqa: S311
        fasta = {f"P{i}": "".join(rng.choices(RESIDUES, k=rng.randint(12, 40))) for i in range(4)}
        source = normalize_il(next(iter(fasta.values())))

        patterns = []
        for _ in range(6):
            start = rng.randrange(max(1, len(source) - 9))
            window = source[start : start + rng.randint(6, 9)]
            if len(window) < 6:
                continue
            cut = rng.randrange(4, len(window))
            bag = "".join(sorted(window[cut : cut + 2]))
            patterns.append(window[:cut] + f"[{bag}]" + window[cut + 2 :])

        for pattern in patterns:
            if prepare_mass_pattern(parse_pattern(pattern, normalize_il)) is None:
                continue
            expected = _brute_force(fasta, pattern)
            got = mass_bag_search([pattern], fasta)[1].get(pattern, set())
            assert got == expected, f"pattern={pattern} fasta={fasta}"

    def test_bag_of_three_against_exhaustive_scan(self):
        fasta = {"P1": "YYPEPKNTIDERWW"}
        pattern = "PEP[GGK]TIDER"
        assert mass_bag_search([pattern], fasta)[1].get(pattern, set()) == _brute_force(fasta, pattern)


def test_counter_bags_are_order_insensitive():
    """A bag's mass must not depend on the order its residues were parsed in."""
    left = prepare_mass_pattern([Counter("GA"), "PEPTIDE"])
    right = prepare_mass_pattern([Counter("AG"), "PEPTIDE"])
    assert left is not None
    assert right is not None
    assert left.schedule[0][2] == pytest.approx(right.schedule[0][2])
