from collections import Counter

import pytest

import kaleidoscope.search as search_module
from alphanovo.utils.anchor_bag_matcher import parse_pattern
from kaleidoscope.coordinate_map import build_personalized_chromosome
from kaleidoscope.orf import six_frame_orfs
from kaleidoscope.search import (
    Hit,
    PeptideSearcher,
    bag_variants,
    normalize_il,
    normalized_swaps,
    verify_pattern,
    verify_prefix_backward,
)
from kaleidoscope.translate import CODON_TABLE


def _queries(*patterns: str) -> dict[str, tuple[str, ...]]:
    return {pattern: (normalize_il(pattern.replace("[", "").replace("]", "")),) for pattern in patterns}


def _orfs_for(aa: str):
    inv = {v: k for k, v in CODON_TABLE.items()}
    ref = "".join(inv[a] for a in aa) + "TAA"
    seq, m = build_personalized_chromosome("1", ref, [])
    return list(six_frame_orfs(seq, m, min_len=3))


def test_normalize_il():
    # package source of truth: I/L collapse to canonical I (plus strip/upper)
    assert normalize_il("PEPTLDE") == "PEPTIDE"
    assert normalize_il(" peptlde ") == "PEPTIDE"


def test_finds_peptide_and_resolves_locus():
    ref = "ATGGCTTGTAAA"  # M A C K  on + frame 0
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs(seq, m, min_len=3)
    s = PeptideSearcher(_queries(normalize_il("MACK")))
    hits = [h for h in s.search(orfs) if h.pattern == "MACK"]
    assert hits
    abs_start = hits[0].orf.aa_offset + hits[0].aa_start
    rp = hits[0].orf.locus.resolve(abs_start, 4)
    assert [r.pos for r in rp][:3] == [0, 1, 2]


def test_iter_search_preserves_materialized_search_order():
    orfs = _orfs_for("MACKPEPTIDEK")
    searcher = PeptideSearcher(_queries("MACKPEPTIDEK", "MACKPE[IPT]DEK"))

    assert list(searcher.iter_search(orfs)) == searcher.search(orfs)


def test_il_equivalence_matches():
    orfs = _orfs_for("MALCK")
    searcher = PeptideSearcher(_queries("MAICK"))

    assert any(hit.pattern == "MAICK" and hit.resolved_seq == "MALCK" for hit in searcher.search(orfs))


def test_no_bag_pattern_matches_like_today_and_sets_resolved_seq():
    orfs = _orfs_for("MACKDEFGHIK")
    s = PeptideSearcher(_queries("MACKDEFGHIK"))
    hits = [h for h in s.search(orfs) if h.resolved_seq == "MACKDEFGHIK"]
    assert hits and hits[0].pattern == "MACKDEFGHIK" and hits[0].match_mode == "both"


def test_bag_pattern_resolves_to_genome_order():
    orfs = _orfs_for("MACKPEPTIDEK")
    s = PeptideSearcher(_queries("MACKPE[IPT]DEK"))  # bag {I,P,T}; genome spells PTI -> resolved PEPTIDE...
    hits = [h for h in s.search(orfs) if h.pattern == "MACKPE[IPT]DEK"]
    assert hits
    assert any("PEPTIDE" in hit.resolved_seq and hit.match_mode == "bag_resolved" for hit in hits)


def test_seeded_bag_search_normalizes_il_inside_bags() -> None:
    pattern = "MACKPE[LPT]DEK"
    source = "MACKPELPTDEK"
    reference = "MACKPEPTIDEK"

    hits = PeptideSearcher({pattern: (source,)}).search(_orfs_for(reference))

    assert any(hit.pattern == pattern and hit.resolved_seq == reference for hit in hits)


def test_sub_floor_pattern_searches_resolved_sequence():
    orfs = _orfs_for("MACKADNCEK")
    searcher = PeptideSearcher(_queries("AD[N]CE"))
    hits = [hit for hit in searcher.search(orfs) if hit.pattern == "AD[N]CE"]
    assert hits and {hit.match_mode for hit in hits} == {"both"}
    assert "ADNCE" in hits[0].resolved_seq


@pytest.mark.parametrize(
    ("query", "mass_equivalent_reference"),
    [
        ("MACKADFHIK", "MACKEGFHIK"),
        ("MNK", "MGGK"),
    ],
)
def test_plain_queries_do_not_expand_mass_equivalent_sequences(query, mass_equivalent_reference):
    searcher = PeptideSearcher(_queries(query))

    assert not any(hit.pattern == query for hit in searcher.search(_orfs_for(mass_equivalent_reference)))
    assert searcher.min_realized_len == len(query)
    assert searcher.max_realized_len == len(query)


def test_bag_variants_includes_identity_and_mass_equivalents():
    swaps = normalized_swaps()
    variants = bag_variants(Counter("NPT"), swaps)  # N == GG by mass
    assert Counter("NPT") in variants
    assert Counter("GGPT") in variants  # N -> GG expands the multiset by one residue


def test_searchable_bag_patterns_do_not_apply_swaps_to_anchors():
    cases = [
        ("AD[N]MACKDEFHIK", "EGNMACKDEFHIK"),
        ("MACKAD[N]FHIK", "MACKEGNFHIK"),
        ("MACKDEF[N]ADHIK", "MACKDEFNEGHIK"),
    ]

    for pattern, reference in cases:
        hits = PeptideSearcher(_queries(pattern)).search(_orfs_for(reference))
        assert not any(hit.pattern == pattern and hit.resolved_seq == reference for hit in hits)


def test_bag_variants_support_every_mass_equivalent_fragment():
    swaps = normalized_swaps()

    for original, replacement in swaps:
        assert Counter(replacement) in bag_variants(Counter(original), swaps)


def test_seeded_bag_search_rejects_cumulative_mass_error_across_bags():
    pattern = "[DY]AAA[DY]"
    source = "YDAAAYD"
    reference = "MFAAAMF"

    hits = PeptideSearcher({pattern: (source,)}, bag_min_seed=3).search(_orfs_for(reference))

    assert not any(hit.pattern == pattern and hit.resolved_seq == reference for hit in hits)


def test_fragment_realization_uses_precursor_relative_mass_tolerance():
    pattern = "ACDEFGHIK[GV]"
    source = "ACDEFGHIKR"
    realization = "ACDEFGHIKGV"
    searcher = PeptideSearcher(
        {pattern: (source,)},
        fragment_sequences={(pattern, source): (realization,)},
    )

    hits = searcher.search(_orfs_for(realization))

    assert any(hit.pattern == pattern and hit.resolved_seq == realization for hit in hits)


def test_short_fragment_realization_rejects_the_same_mass_gap():
    pattern = "A[GV]"
    source = "AR"

    with pytest.raises(ValueError, match="is not mass-equivalent"):
        PeptideSearcher(
            {pattern: (source,)},
            fragment_sequences={(pattern, source): ("AGV",)},
        )


def test_verify_matches_bag_in_genome_order():
    elements = parse_pattern("PE[IPT]DE")  # bag {I,P,T} in any order
    seq = "PEPTIDE"  # genome order P,T,I inside the bag window
    assert verify_pattern(elements, seq, 0, normalized_swaps()) == len(seq)


def test_verify_rejects_wrong_composition():
    elements = parse_pattern("PE[IPT]DE")
    assert verify_pattern(elements, "PEXYZDE", 0, normalized_swaps()) is None


def test_seeded_bag_search_allows_only_one_peptide_wide_mass_substitution():
    pattern = "ACDEFG[GHIK][LMNP]"
    source = "ACDEFGHIKLMNP"
    reference_requiring_two_swaps = "ACDEFGGGHIKGGLMNP"
    searcher = PeptideSearcher({pattern: (source,)})

    hits = searcher.search(_orfs_for(reference_requiring_two_swaps))

    assert not any(hit.pattern == pattern for hit in hits)


def test_verify_variable_length_bag_under_swap():
    elements = parse_pattern("A[NPT]K")  # bag {N,P,T}; genome spells it GGPT (N->GG)
    seq = "AGGPTK"
    assert verify_pattern(elements, seq, 0, normalized_swaps()) == len(seq)


def test_verify_uses_identity_bag_read_when_it_matches():
    # bag {N} identity read matches "N" (len 1) directly in the window
    elements = parse_pattern("A[N]K")
    assert verify_pattern(elements, "ANK", 0, normalized_swaps()) == 3


def test_verify_matches_via_longer_swap_variant_when_identity_fails():
    # bag {N}: identity window "G" (len 1) fails composition; the N->GG variant matches "GG" (len 2)
    elements = parse_pattern("A[N]K")
    assert verify_pattern(elements, "AGGK", 0, normalized_swaps()) == 4


@pytest.mark.parametrize(
    ("elements", "seq", "position", "backward", "expected", "compiled_expected"),
    [
        (parse_pattern("A[N]K"), "ANK", 0, False, 3, (3, 0)),
        (parse_pattern("A[N]K"), "AGGK", 0, False, 4, (4, 1)),
        (parse_pattern("AD[N]"), "WN", 0, False, None, None),
        (parse_pattern("M[N]"), "MNACDEF", 2, True, 0, (0, 0)),
        (parse_pattern("M[N]"), "MGGACDEF", 3, True, 0, (0, 1)),
        (parse_pattern("[N]AD"), "GGWACDEF", 3, True, None, None),
    ],
)
def test_compiled_verifiers_and_public_wrappers_preserve_first_success_dfs(
    elements,
    seq,
    position,
    backward,
    expected,
    compiled_expected,
):
    swaps = normalized_swaps()
    compiled = search_module._compile_elements(elements, swaps)

    if backward:
        assert verify_prefix_backward(elements, seq, position, swaps) == expected
        actual = search_module._verify_compiled_prefix_backward(compiled, seq, position)
    else:
        assert verify_pattern(elements, seq, position, swaps) == expected
        actual = search_module._verify_compiled_pattern(compiled, seq, position)

    assert actual == compiled_expected


def test_search_reuses_compiled_shared_bags_and_filters_non_equivalent_queries(monkeypatch):
    pattern_sequences = {
        "ACDEF[N]K": ("ACDEFNK", "ACDEFKN"),
        "M[N]ACDEF": ("MNACDEF", "MANACDEF"),
    }
    forward_orf = next(orf for orf in _orfs_for("ACDEFGGK") if orf.seq == "ACDEFGGK")
    backward_orf = next(orf for orf in _orfs_for("MGGACDEF") if orf.seq == "MGGACDEF")
    searcher = PeptideSearcher(pattern_sequences, bag_min_seed=3)

    def reject_per_hit_reconstruction(*_args, **_kwargs):
        raise AssertionError("bag variants must be compiled before seed hits are verified")

    monkeypatch.setattr(search_module, "bag_variants", reject_per_hit_reconstruction)

    assert searcher.search((forward_orf, backward_orf)) == [
        Hit(
            "ACDEF[N]K",
            "ACDEFKN",
            forward_orf,
            0,
            8,
            "ACDEFGGK",
            "bag_resolved",
            frozenset({"bag_seeded"}),
        ),
        Hit(
            "ACDEF[N]K",
            "ACDEFNK",
            forward_orf,
            0,
            8,
            "ACDEFGGK",
            "bag_resolved",
            frozenset({"bag_seeded"}),
        ),
        Hit(
            "M[N]ACDEF",
            "MNACDEF",
            backward_orf,
            0,
            8,
            "MGGACDEF",
            "bag_resolved",
            frozenset({"bag_seeded"}),
        ),
    ]


def test_search_compiles_only_seed_eligible_bag_patterns(monkeypatch):
    compile_calls = []
    original_compile = search_module._compile_elements

    def record_compile(elements, swaps):
        compile_calls.append(elements)
        return original_compile(elements, swaps)

    monkeypatch.setattr(search_module, "_compile_elements", record_compile)
    PeptideSearcher(
        {
            "PEPTIDE": ("PEPTIDE",),
            "[PEPTIDE]": ("PEPTIDE",),
            "PEP[TIDE]": ("PEPTIDE",),
            "PEPTID[EK]": ("PEPTIDEK",),
        },
        bag_min_seed=6,
    )

    assert len(compile_calls) == 1


def test_search_variable_length_bag_before_seed_anchor():
    # bag {N} BEFORE the seed anchor; genome spells it GG (N->GG, +1 length) -> must still match
    orfs = _orfs_for("MGGACDEFHIK")
    s = PeptideSearcher(_queries("M[N]ACDEFHIK"))
    hits = [h for h in s.search(orfs) if h.pattern == "M[N]ACDEFHIK"]
    assert hits
    assert "GGACDEFHIK" in hits[0].resolved_seq
    assert any(hit.match_mode == "bag_resolved" for hit in hits)


@pytest.mark.parametrize(("pattern", "alternate"), [("AD", "W"), ("N", "GG")])
def test_plain_query_realized_length_bounds_exclude_mass_swaps(pattern, alternate):
    searcher = PeptideSearcher(_queries(pattern))
    own_hits = searcher.search(_orfs_for(f"M{pattern}K"))
    alternate_hits = searcher.search(_orfs_for(f"M{alternate}K"))

    assert any(hit.pattern == pattern and hit.resolved_seq == pattern for hit in own_hits)
    assert not any(hit.pattern == pattern for hit in alternate_hits)
    assert searcher.min_realized_len == len(pattern)
    assert searcher.max_realized_len == len(pattern)


def test_sub_floor_realized_length_bounds_include_explicit_fragment_sequence():
    pattern = "A[GG]K"
    searcher = PeptideSearcher(
        {pattern: ("ANK",)},
        fragment_sequences={(pattern, "ANK"): ("AGGK",)},
    )
    hits = [
        hit for reference in ("ANK", "AGGK") for hit in searcher.search(_orfs_for(reference)) if hit.pattern == pattern
    ]

    assert searcher.min_realized_len == 3
    assert searcher.max_realized_len == 4
    assert {(hit.resolved_seq, hit.match_mode) for hit in hits} == {
        ("ANK", "resolved_sequence"),
        ("AGGK", "bag_resolved"),
    }


def test_seeded_bag_realized_length_bounds_expand_only_bag_elements():
    searcher = PeptideSearcher(_queries("N[AD]CCCC"), bag_min_seed=3)
    references = ("NWCCCC", "NADCCCC", "GGWCCCC", "GGADCCCC")
    hits = [
        hit
        for reference in references
        for hit in searcher.search(_orfs_for(reference))
        if hit.pattern == "N[AD]CCCC" and hit.resolved_seq == reference
    ]

    assert searcher.min_realized_len == 6
    assert searcher.max_realized_len == 7
    assert {hit.resolved_seq for hit in hits} == {"NADCCCC"}
    assert {hit.match_len for hit in hits} == {7}
    assert all(searcher.min_realized_len <= hit.match_len <= searcher.max_realized_len for hit in hits)


def test_bag_min_seed_changes_only_bag_resolved_hits():
    pattern = "ACDEF[NPT]YK"
    queries = {pattern: ("ACDEFNPTYK",)}
    orfs = _orfs_for("MACDEFNPTYK") + _orfs_for("MACDEFPTNYK")

    broad_hits = PeptideSearcher(queries, bag_min_seed=3).search(orfs)
    narrow_hits = PeptideSearcher(queries, bag_min_seed=6).search(orfs)

    broad_exact = {
        (hit.query_sequence, hit.resolved_seq) for hit in broad_hits if hit.match_mode in ("resolved_sequence", "both")
    }
    narrow_exact = {
        (hit.query_sequence, hit.resolved_seq) for hit in narrow_hits if hit.match_mode in ("resolved_sequence", "both")
    }
    assert broad_exact == narrow_exact == {("ACDEFNPTYK", "ACDEFNPTYK")}

    broad_bag = {hit.resolved_seq for hit in broad_hits if hit.match_mode in ("bag_resolved", "both")}
    narrow_bag = {hit.resolved_seq for hit in narrow_hits if hit.match_mode in ("bag_resolved", "both")}
    assert {"ACDEFNPTYK", "ACDEFPTNYK"} <= broad_bag
    assert narrow_bag == {"ACDEFNPTYK"}


def test_structurally_subfloor_bag_searches_source_not_bracket_literal():
    pattern = "AD[NPT]CE"
    queries = {pattern: ("ADPTNCE",)}
    orfs = _orfs_for("MADPTNCEK") + _orfs_for("MADNPTCEK")

    hits = PeptideSearcher(queries, bag_min_seed=6).search(orfs)

    assert {(hit.query_sequence, hit.resolved_seq, hit.match_mode) for hit in hits if hit.pattern == pattern} == {
        ("ADPTNCE", "ADPTNCE", "both")
    }


def test_all_sequences_for_one_pattern_receive_exact_search():
    pattern = "ACDEF[NPT]YK"
    sequences = ("ACDEFNPTYK", "ACDEFPTNYK")
    orfs = _orfs_for("MACDEFNPTYK") + _orfs_for("MACDEFPTNYK")

    hits = PeptideSearcher({pattern: sequences}, bag_min_seed=8).search(orfs)

    assert {
        (hit.query_sequence, hit.resolved_seq) for hit in hits if hit.match_mode in ("resolved_sequence", "both")
    } == {(sequence, sequence) for sequence in sequences}


@pytest.mark.parametrize("bag_min_seed", [-1, 0, 1, 2])
def test_bag_min_seed_rejects_values_below_three(bag_min_seed):
    with pytest.raises(ValueError, match="bag_min_seed must be at least 3"):
        PeptideSearcher({"PEPTIDE": ("PEPTIDE",)}, bag_min_seed=bag_min_seed)


def test_search_summary_reports_bag_eligibility_classes():
    searcher = PeptideSearcher(
        {
            "PEPTIDE": ("PEPTIDE",),
            "ACDEFG[NPT]YK": ("ACDEFGNPTYK",),
            "ACDEF[NPT]YK": ("ACDEFNPTYK",),
            "AD[NPT]CE": ("ADPTNCE",),
        },
        bag_min_seed=6,
        isobaric=False,
    )

    assert searcher.summary.no_bag_patterns == 1
    assert searcher.summary.bag_eligible_patterns == 1
    assert searcher.summary.bag_skipped_by_threshold_patterns == 1
    assert searcher.summary.structurally_subfloor_patterns == 1
    assert searcher.summary.bag_resolved_sequence_keys == 3


@pytest.mark.parametrize(
    ("source_fragment", "alternate_fragment", "protected_residue"),
    [
        ("AC", "SS", "C"),
        ("GM", "ST", "M"),
        ("SS", "AC", "S"),
    ],
)
def test_bag_seeded_swaps_preserve_modified_residue_counts(
    source_fragment: str,
    alternate_fragment: str,
    protected_residue: str,
) -> None:
    anchor = "A" * 30
    pattern = f"[{source_fragment}]{anchor}"
    source = f"{source_fragment}{anchor}"
    alternate = f"{alternate_fragment}{anchor}"
    unprotected = PeptideSearcher({pattern: (source,)})
    protected = PeptideSearcher(
        {pattern: (source,)},
        protected_residues={(pattern, source): frozenset({protected_residue})},
    )

    assert any(
        hit.query_sequence == source and hit.resolved_seq == alternate and "bag_seeded" in hit.search_routes
        for hit in unprotected.search(_orfs_for(alternate))
    )
    assert not any(
        hit.query_sequence == source and hit.resolved_seq == alternate and "bag_seeded" in hit.search_routes
        for hit in protected.search(_orfs_for(alternate))
    )


def test_modified_residue_protection_allows_count_preserving_bag_reordering() -> None:
    pattern = "[AC]AAAAAA"
    source = "ACAAAAAA"
    reordered = "CAAAAAAA"
    searcher = PeptideSearcher(
        {pattern: (source,)},
        protected_residues={(pattern, source): frozenset({"C"})},
    )

    assert any(
        hit.query_sequence == source and hit.resolved_seq == reordered and "bag_seeded" in hit.search_routes
        for hit in searcher.search(_orfs_for(reordered))
    )


def test_modified_residue_protection_allows_swaps_on_other_residues() -> None:
    anchor = "A" * 30
    pattern = f"M[AC]{anchor}"
    source = f"MAC{anchor}"
    alternate = f"MSS{anchor}"
    searcher = PeptideSearcher(
        {pattern: (source,)},
        protected_residues={(pattern, source): frozenset({"M"})},
    )

    assert any(
        hit.query_sequence == source and hit.resolved_seq == alternate and "bag_seeded" in hit.search_routes
        for hit in searcher.search(_orfs_for(alternate))
    )


def test_modified_residue_protection_is_query_specific() -> None:
    anchor = "A" * 30
    pattern = f"[AC]{anchor}"
    protected_source = f"AC{anchor}"
    unprotected_source = f"SS{anchor}"
    searcher = PeptideSearcher(
        {pattern: (protected_source, unprotected_source)},
        protected_residues={
            (pattern, protected_source): frozenset({"C"}),
            (pattern, unprotected_source): frozenset(),
        },
    )

    hits = searcher.search(_orfs_for(unprotected_source))

    assert not any(hit.query_sequence == protected_source and "bag_seeded" in hit.search_routes for hit in hits)
    assert any(hit.query_sequence == unprotected_source and "bag_seeded" in hit.search_routes for hit in hits)
