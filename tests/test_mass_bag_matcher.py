"""Tests for modification-aware fixed-mass matching.

Targeted cases define the prediction-mass and reference-modification semantics.
The seeded oracle additionally compares the canonical subset against an independent
scan over every reference window length.
"""

import random

import numpy as np
import pytest

from alphanovo.constants import MODIFICATIONS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import normalize_il, parse_pattern
from alphanovo.utils.mass_bag_matcher import (
    HEAVIEST,
    LIGHTEST,
    MAX_BAG_VARIABLE_MODIFICATIONS,
    SENTINEL_MASS,
    BagMass,
    FixedMassQuery,
    build_mass_proteome,
    fixed_mass_search,
    fixed_mass_search_exhaustive,
    prepare_mass_query,
    residue_mass_table,
)
from alphanovo.utils.mass_equivalent import AA_MASS, MASS_TOL

RESIDUES = "GAVIPFWMSTCYHDENQKR"


@pytest.fixture
def toy() -> dict[str, str]:
    return {"P1": "YYPEPNTIDERWW", "P2": "GGGGPEPQTIDEACKRR"}


def _canonical_query(pattern: str) -> FixedMassQuery:
    """Build a fixed-mass query for an unmodified visible prediction."""
    masses = tuple(AA_MASS[normalize_il(residue)] for residue in pattern if residue not in "[]")
    return FixedMassQuery(pattern, masses)


def _search(
    patterns: list[str],
    fasta: dict[str, str],
    *,
    find_any: bool = False,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Adapt canonical test patterns to the explicit query API."""
    queries = [_canonical_query(pattern) for pattern in patterns]
    not_found, query_to_proteins, protein_to_queries = fixed_mass_search(queries, fasta, find_any=find_any)
    return (
        {query.pattern for query in not_found},
        {query.pattern: proteins for query, proteins in query_to_proteins.items()},
        {protein: {query.pattern for query in matched} for protein, matched in protein_to_queries.items()},
    )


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


class TestPredictionMassContract:
    def test_bag_mass_is_sum_of_original_prediction_tokens(self):
        alphabet = Alphabet()
        tokens = [
            alphabet.cls_idx,
            alphabet.tok_to_idx["P"],
            alphabet.tok_to_idx["E"],
            alphabet.tok_to_idx["P"],
            alphabet.tok_to_idx["A"],
            alphabet.tok_to_idx["[Carbamidomethyl@C]"],
            alphabet.tok_to_idx["T"],
            alphabet.tok_to_idx["I"],
            alphabet.tok_to_idx["D"],
            alphabet.tok_to_idx["E"],
            alphabet.eos_idx,
            alphabet.padding_idx,
        ]

        query = FixedMassQuery.from_tokens("PEP[AC]TIDE", tokens, alphabet)
        elements = prepare_mass_query(query)

        assert isinstance(elements[1], BagMass)
        expected = AA_MASS["A"] + alphabet.masses["[Carbamidomethyl@C]"]
        assert elements[1].mass == pytest.approx(expected)
        assert elements[1].mass != pytest.approx(AA_MASS["A"] + AA_MASS["C"])

    def test_pattern_must_have_one_mass_per_prediction_residue(self):
        with pytest.raises(ValueError, match="contains 7 residues"):
            FixedMassQuery("PEPTIDE", (AA_MASS["P"],))

    def test_empty_query_is_rejected(self):
        with pytest.raises(ValueError, match="at least one residue"):
            FixedMassQuery("", ())

    def test_single_residue_bag_is_rejected(self):
        with pytest.raises(ValueError, match="at least two"):
            _canonical_query("PEP[S]TIDE")

    def test_n_terminal_modification_attaches_to_first_resolved_residue(self):
        alphabet = Alphabet()
        tokens = [
            alphabet.cls_idx,
            alphabet.tok_to_idx["[Acetyl@Any_N-term]"],
            *(alphabet.tok_to_idx[residue] for residue in "PEPTIDE"),
            alphabet.eos_idx,
        ]

        query = FixedMassQuery.from_tokens("PEP[TI]DE", tokens, alphabet)

        assert query.residue_masses[0] == pytest.approx(alphabet.masses["P"] + alphabet.masses["[Acetyl@Any_N-term]"])
        assert isinstance(prepare_mass_query(query)[1], BagMass)

    def test_terminal_modification_is_included_when_terminal_residue_is_in_bag(self):
        alphabet = Alphabet()
        n_terminal_tokens = [
            alphabet.cls_idx,
            alphabet.tok_to_idx["[Acetyl@Any_N-term]"],
            *(alphabet.tok_to_idx[residue] for residue in "PEPTIDE"),
            alphabet.eos_idx,
        ]
        c_terminal_tokens = [
            alphabet.cls_idx,
            *(alphabet.tok_to_idx[residue] for residue in "PEPTIDE"),
            alphabet.tok_to_idx["[Amidated@Any_C-term]"],
            alphabet.eos_idx,
        ]

        n_terminal = prepare_mass_query(FixedMassQuery.from_tokens("[PE]PTIDE", n_terminal_tokens, alphabet))
        c_terminal = prepare_mass_query(FixedMassQuery.from_tokens("PEPTI[DE]", c_terminal_tokens, alphabet))

        assert isinstance(n_terminal[0], BagMass)
        assert n_terminal[0].mass == pytest.approx(
            alphabet.masses["P"] + alphabet.masses["E"] + alphabet.masses["[Acetyl@Any_N-term]"]
        )
        assert isinstance(c_terminal[-1], BagMass)
        assert c_terminal[-1].mass == pytest.approx(
            alphabet.masses["D"] + alphabet.masses["E"] + alphabet.masses["[Amidated@Any_C-term]"]
        )


class TestMatching:
    def test_composition_equal_fixed_mass_matches(self, toy):
        assert _search(["PEP[NT]IDER"], toy, find_any=True)[1]

    @pytest.mark.parametrize(
        ("pattern", "protein"),
        [("PEP[GG]TIDER", "P1"), ("PEP[AG]TIDEACK", "P2")],
    )
    def test_mass_equal_decompositions_match(self, toy, pattern, protein):
        hits = _search([pattern], toy, find_any=True)[1]
        assert (pattern in hits) == (protein is not None)
        if protein:
            assert hits[pattern] == {protein}

    def test_permutations_of_a_bag_all_match(self, toy):
        for bag in ("[NT]", "[TN]"):
            assert _search([f"PEP{bag}IDER"], toy, find_any=True)[1]

    def test_wrong_mass_is_rejected(self, toy):
        assert _search(["PEP[WW]TIDER"], toy, find_any=True)[0] == {"PEP[WW]TIDER"}

    def test_bag_cannot_span_a_protein_boundary(self):
        split = {"P1": "AAAAAAPEPTID", "P2": "ERWWWWWW"}
        assert _search(["PEPTID[ER]WWWW"], split, find_any=True)[0]

    def test_boundary_guard_does_not_rely_on_the_sentinel_mass(self, monkeypatch):
        """With a residue-sized sentinel the spanning window is mass-plausible."""
        monkeypatch.setattr("alphanovo.utils.mass_bag_matcher.SENTINEL_MASS", AA_MASS["G"])
        split = {"P1": "AAAAAAPEPTID", "P2": "ERWWWWWW"}
        for bag in ("[ER]", "[GER]", "[EGR]"):
            assert _search([f"PEPTID{bag}WWWW"], split, find_any=True)[0], bag

    def test_a_rejected_spanning_span_does_not_mask_a_later_real_match(self):
        """Containment is applied before find_any truncates to one candidate."""
        fasta = {"P1": "AAAAPEPTID", "P2": "ERAAAAAAAAPEPTIDERWWWW"}
        hits = _search(["PEPTID[ER]WWWW"], fasta, find_any=True)[1]
        assert hits.get("PEPTID[ER]WWWW") == {"P2"}

    def test_bag_cannot_span_an_unknown_residue(self):
        fasta = {"P1": "YYPEPXTIDERWW"}
        assert _search(["PEP[GG]TIDER"], fasta, find_any=True)[0]

    def test_prediction_mass_not_visible_bag_letter_controls_matching(self):
        fasta = {"P1": "PEPADTIDE"}
        canonical = _canonical_query("PEP[AN]TIDE")
        residue_masses = list(canonical.residue_masses)
        residue_masses[4] = AA_MASS["D"]
        deamidated = FixedMassQuery("PEP[AN]TIDE", tuple(residue_masses))

        not_found, matches, _ = fixed_mass_search([canonical, deamidated], fasta)

        assert not_found == {canonical}
        assert matches == {deamidated: {"P1"}}

    def test_find_any_returns_the_first_match_in_proteome_order(self):
        fasta = {"P1": "PEPNTIDER" + "X" * 5 + "PEPNTIDER", "P2": "PEPNTIDER"}
        matches = _search(["PEP[NT]IDER"], fasta, find_any=True)
        assert matches[1]["PEP[NT]IDER"] == {"P1"}

    def test_find_any_scans_the_complete_protein(self):
        """The semantic reference scans the complete protein."""
        filler = "A" * 50
        fasta = {"P1": filler + "PEPNTIDER"}
        assert _search(["PEP[NT]IDER"], fasta, find_any=True)[1]


class TestReferenceModifications:
    def test_one_resolved_token_can_match_two_reference_residues(self):
        query = _canonical_query("PEPNTIDE")

        assert fixed_mass_search([query], {"P1": "PEPGGTIDE"})[1] == {query: {"P1"}}

    @pytest.mark.parametrize(
        ("prediction", "reference"),
        [
            ("PEPGGTIDE", "PEPNTIDE"),
            ("PEPAGTIDE", "PEPQTIDE"),
            ("PEPADIDE", "PEPEGIDE"),
            ("SAMPETIDE", "SAMEPTIDE"),
        ],
    )
    def test_resolved_prediction_tokens_are_never_pooled(self, prediction, reference):
        query = _canonical_query(prediction)

        assert fixed_mass_search([query], {"P1": reference})[0] == {query}

    @pytest.mark.parametrize(
        ("prediction", "reference"),
        [
            ("PEPDTIDE", "PEPNTIDE"),
            ("PEPETIDE", "PEPQTIDE"),
        ],
    )
    def test_resolved_deamidation_is_a_local_free_explanation(self, prediction, reference):
        query = _canonical_query(prediction)
        assert fixed_mass_search([query], {"P1": reference})[1] == {query: {"P1"}}

    def test_resolved_cam_c_matches_modified_c_and_canonical_cg(self):
        query = _canonical_query("PEPCTIDE")
        masses = list(query.residue_masses)
        masses[3] += MODIFICATIONS["[Carbamidomethyl@C]"]
        cam_query = FixedMassQuery(query.pattern, tuple(masses))
        fasta = {"modified_C": "PEPCTIDE", "canonical_CG": "PEPCGTIDE"}

        assert fixed_mass_search([cam_query], fasta)[1] == {cam_query: {"modified_C", "canonical_CG"}}

    def test_two_reference_modifications_inside_one_fixed_mass_match(self):
        query = _canonical_query("PEP[DDD]TIDE")
        fasta = {"two": "PEPNNDTIDE", "three": "PEPNNNTIDE"}

        assert MAX_BAG_VARIABLE_MODIFICATIONS == 2
        assert fixed_mass_search([query], fasta)[1] == {query: {"two"}}

    def test_modification_limit_is_shared_across_bags(self):
        two = _canonical_query("PEPT[AD]TI[AD]TAIL")
        three = _canonical_query("PEPT[AD]T[AD][AD]TAIL")
        fasta = {"two": "PEPTANTIANTAIL", "three": "PEPTANTANANTAIL"}

        not_found, matches, _ = fixed_mass_search([two, three], fasta)

        assert matches[two] == {"two"}
        assert three in not_found

    def test_resolved_modification_does_not_use_the_bag_budget(self):
        query = _canonical_query("DPEP[DD]TIDE")
        fasta = {"P1": "NPEPNNTIDE"}

        assert fixed_mass_search([query], fasta)[1] == {query: {"P1"}}

    def test_spaced_resolved_positions_use_three_token_seed(self):
        query = _canonical_query("PEP[NT]T[AG]")
        fasta = {"P1": "XXPEPTNTGAYY"}

        assert fixed_mass_search([query], fasta)[1] == {query: {"P1"}}

    def test_canonical_decomposition_does_not_use_the_bag_budget(self):
        query = _canonical_query("PEPT[AD][AD][AN]TAIL")
        fasta = {"P1": "PEPTANANAGGTAIL"}

        assert fixed_mass_search([query], fasta)[1] == {query: {"P1"}}

    def test_resolved_oxidation_matches_reference_methionine(self):
        query = _canonical_query("PEPMTIDE")
        masses = list(query.residue_masses)
        masses[3] += MODIFICATIONS["[Oxidation@M]"]
        oxidized = FixedMassQuery(query.pattern, tuple(masses))

        assert fixed_mass_search([oxidized], {"P1": "PEPMTIDE"})[1] == {oxidized: {"P1"}}

    @pytest.mark.parametrize(
        ("residue", "modification"),
        [("S", "[Phospho@S]"), ("T", "[Phospho@T]"), ("Y", "[Phospho@Y]")],
    )
    def test_resolved_phosphorylation_matches_reference_residue(self, residue, modification):
        query = _canonical_query(f"PEP{residue}TIDE")
        masses = list(query.residue_masses)
        masses[3] += MODIFICATIONS[modification]
        phosphorylated = FixedMassQuery(query.pattern, tuple(masses))

        assert fixed_mass_search([phosphorylated], {"P1": f"PEP{residue}TIDE"})[1] == {phosphorylated: {"P1"}}

    @pytest.mark.parametrize(
        ("residue", "modification"),
        [("M", "[Oxidation@M]"), ("S", "[Phospho@S]")],
    )
    def test_reference_modification_inside_two_residue_bag_uses_budget(self, residue, modification):
        query = _canonical_query(f"PEPT[A{residue}]TIDE")
        masses = list(query.residue_masses)
        masses[5] += MODIFICATIONS[modification]
        modified = FixedMassQuery(query.pattern, tuple(masses))

        assert fixed_mass_search([modified], {"P1": f"PEPT{residue}ATIDE"})[1] == {modified: {"P1"}}


class TestAgainstSemanticOracle:
    def test_indexed_search_matches_modification_aware_exhaustive_search(self):
        oxidized_bag = _canonical_query("PEPT[AM]TIDE")
        oxidized_masses = list(oxidized_bag.residue_masses)
        oxidized_masses[5] += MODIFICATIONS["[Oxidation@M]"]
        oxidized_bag = FixedMassQuery(oxidized_bag.pattern, tuple(oxidized_masses))

        resolved_phospho = _canonical_query("PEPS[TA]CDE")
        phospho_masses = list(resolved_phospho.residue_masses)
        phospho_masses[3] += MODIFICATIONS["[Phospho@S]"]
        resolved_phospho = FixedMassQuery(resolved_phospho.pattern, tuple(phospho_masses))

        queries = [
            _canonical_query("DPEP[DD]TIDE"),
            oxidized_bag,
            resolved_phospho,
            _canonical_query("PEP[NT]T[AG]"),
        ]
        fasta = {
            "deamidated": "NPEPNNTIDE",
            "oxidized": "PEPTMATIDE",
            "phosphorylated": "PEPSATCDE",
            "spaced": "PEPTNTGA",
            "unrelated": "WYRMKACDEF",
        }

        assert fixed_mass_search(queries, fasta) == fixed_mass_search_exhaustive(queries, fasta)

    def test_one_selected_seed_preserves_token_local_reference_expansion(self):
        query = _canonical_query("NANA")
        fasta = {"mass_equivalent": "GGAGGA", "unrelated": "WYRMK"}

        indexed = fixed_mass_search([query], fasta)
        exhaustive = fixed_mass_search_exhaustive([query], fasta)

        assert indexed == exhaustive
        assert indexed[1] == {query: {"mass_equivalent"}}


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
            cut = rng.randrange(4, len(window) - 1)
            bag = "".join(sorted(window[cut : cut + 2]))
            patterns.append(window[:cut] + f"[{bag}]" + window[cut + 2 :])

        for pattern in patterns:
            expected = _brute_force(fasta, pattern)
            got = _search([pattern], fasta)[1].get(pattern, set())
            assert got == expected, f"pattern={pattern} fasta={fasta}"


def test_visible_bag_order_does_not_change_prediction_mass_sum():
    left = prepare_mass_query(_canonical_query("[GA]PEPTIDE"))
    right = prepare_mass_query(_canonical_query("[AG]PEPTIDE"))

    assert isinstance(left[0], BagMass)
    assert isinstance(right[0], BagMass)
    assert left[0].mass == pytest.approx(right[0].mass)
