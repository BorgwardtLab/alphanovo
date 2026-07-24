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


def test_il_equivalence_matches():
    orfs = _orfs_for("MALCK")
    searcher = PeptideSearcher(_queries("MAICK"))

    assert any(hit.pattern == "MAICK" and hit.resolved_seq == "MALCK" for hit in searcher.search(orfs))


def test_no_bag_pattern_matches_like_today_and_sets_resolved_seq():
    orfs = _orfs_for("MACKDEFGHIK")
    s = PeptideSearcher(_queries("MACKDEFGHIK"))
    hits = [h for h in s.search(orfs) if h.resolved_seq == "MACKDEFGHIK"]
    assert hits and hits[0].pattern == "MACKDEFGHIK" and hits[0].match_mode == "resolved_sequence"


def test_bag_pattern_resolves_to_genome_order():
    orfs = _orfs_for("MACKPEPTIDEK")
    s = PeptideSearcher(_queries("MACKPE[IPT]DEK"))  # bag {I,P,T}; genome spells PTI -> resolved PEPTIDE...
    hits = [h for h in s.search(orfs) if h.pattern == "MACKPE[IPT]DEK"]
    assert hits
    assert any("PEPTIDE" in hit.resolved_seq and hit.match_mode == "bag_resolved" for hit in hits)


def test_sub_floor_pattern_searches_resolved_sequence():
    orfs = _orfs_for("MACKADNCEK")
    searcher = PeptideSearcher(_queries("AD[N]CE"))
    hits = [hit for hit in searcher.search(orfs) if hit.pattern == "AD[N]CE"]
    assert hits and {hit.match_mode for hit in hits} == {"resolved_sequence"}
    assert "ADNCE" in hits[0].resolved_seq


def test_no_bag_isobaric_uses_full_swap_table():
    # AD <-> EG is a di-AA mass equivalence absent from the narrow N/Q set; the no-bag path must find it.
    orfs = _orfs_for("MACKEGFHIK")  # genome has EG where the prediction said AD
    s = PeptideSearcher(_queries("MACKADFHIK"))
    assert any(h.pattern == "MACKADFHIK" and "EG" in h.resolved_seq for h in s.search(orfs))


def test_no_bag_search_supports_every_mass_equivalent_fragment():
    swaps = normalized_swaps()
    patterns = {f"M{original}K" for original, _replacement in swaps}
    references = {f"M{replacement}K" for _original, replacement in swaps}
    orfs = [orf for reference in references for orf in _orfs_for(reference) if orf.seq == reference]

    found = {(hit.pattern, hit.resolved_seq) for hit in PeptideSearcher(_queries(*patterns)).search(orfs)}
    expected = {(f"M{original}K", f"M{replacement}K") for original, replacement in swaps}

    assert expected <= found


def test_bag_variants_includes_identity_and_mass_equivalents():
    swaps = normalized_swaps()
    variants = bag_variants(Counter("NPT"), swaps)  # N == GG by mass
    assert Counter("NPT") in variants
    assert Counter("GGPT") in variants  # N -> GG expands the multiset by one residue


def test_searchable_bag_patterns_apply_isobaric_swaps_to_anchors():
    cases = [
        ("AD[N]MACKDEFHIK", "EGNMACKDEFHIK"),
        ("MACKAD[N]FHIK", "MACKEGNFHIK"),
        ("MACKDEF[N]ADHIK", "MACKDEFNEGHIK"),
    ]

    for pattern, reference in cases:
        hits = PeptideSearcher(_queries(pattern)).search(_orfs_for(reference))
        assert any(hit.pattern == pattern and hit.resolved_seq == reference for hit in hits)


def test_bag_variants_support_every_mass_equivalent_fragment():
    swaps = normalized_swaps()

    for original, replacement in swaps:
        assert Counter(replacement) in bag_variants(Counter(original), swaps)


def test_verify_matches_bag_in_genome_order():
    elements = parse_pattern("PE[IPT]DE")  # bag {I,P,T} in any order
    seq = "PEPTIDE"  # genome order P,T,I inside the bag window
    assert verify_pattern(elements, seq, 0, normalized_swaps()) == len(seq)


def test_verify_rejects_wrong_composition():
    elements = parse_pattern("PE[IPT]DE")
    assert verify_pattern(elements, "PEXYZDE", 0, normalized_swaps()) is None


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
    ("elements", "seq", "position", "backward", "expected"),
    [
        (parse_pattern("A[N]K"), "ANK", 0, False, 3),
        (parse_pattern("A[N]K"), "AGGK", 0, False, 4),
        (parse_pattern("AD[N]"), "WN", 0, False, 2),
        (parse_pattern("M[N]"), "MNACDEF", 2, True, 0),
        (parse_pattern("M[N]"), "MGGACDEF", 3, True, 0),
        (parse_pattern("[N]AD"), "GGWACDEF", 3, True, 0),
    ],
)
def test_compiled_verifiers_and_public_wrappers_preserve_first_success_dfs(elements, seq, position, backward, expected):
    swaps = normalized_swaps()
    compiled = search_module._compile_elements(elements, swaps)

    if backward:
        assert verify_prefix_backward(elements, seq, position, swaps) == expected
        actual = search_module._verify_compiled_prefix_backward(compiled, seq, position)
    else:
        assert verify_pattern(elements, seq, position, swaps) == expected
        actual = search_module._verify_compiled_pattern(compiled, seq, position)

    assert actual == expected


def test_search_reuses_compiled_shared_bags_and_preserves_exact_hit_records(monkeypatch):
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
        Hit("ACDEF[N]K", "ACDEFKN", forward_orf, 0, 8, "ACDEFGGK", "bag_resolved"),
        Hit("ACDEF[N]K", "ACDEFNK", forward_orf, 0, 8, "ACDEFGGK", "bag_resolved"),
        Hit("ACDEF[N]K", "ACDEFNK", forward_orf, 0, 8, "ACDEFGGK", "resolved_sequence"),
        Hit("M[N]ACDEF", "MNACDEF", backward_orf, 0, 8, "MGGACDEF", "resolved_sequence"),
        Hit("M[N]ACDEF", "MANACDEF", backward_orf, 0, 8, "MGGACDEF", "bag_resolved"),
        Hit("M[N]ACDEF", "MNACDEF", backward_orf, 0, 8, "MGGACDEF", "bag_resolved"),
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


def test_realized_length_bounds_cover_plain_variable_length_swaps():
    for pattern, references in (("AD", ("W", "AD")), ("N", ("N", "GG"))):
        searcher = PeptideSearcher(_queries(pattern))
        hits = [
            hit
            for reference in references
            for hit in searcher.search(_orfs_for(f"M{reference}K"))
            if hit.pattern == pattern and hit.resolved_seq == reference
        ]

        assert searcher.min_realized_len == 1
        assert searcher.max_realized_len == 2
        assert {hit.match_len for hit in hits} == {1, 2}
        assert all(searcher.min_realized_len <= hit.match_len <= searcher.max_realized_len for hit in hits)

    for property_name in ("min_realized_len", "max_realized_len"):
        with pytest.raises(AttributeError):
            setattr(searcher, property_name, 0)


def test_sub_floor_realized_length_bounds_use_registered_exact_variants():
    searcher = PeptideSearcher(_queries("N[N]C"))
    references = ("NNC", "GGNC")
    hits = [
        hit
        for reference in references
        for hit in searcher.search(_orfs_for(reference))
        if hit.pattern == "N[N]C" and hit.resolved_seq == reference
    ]

    assert searcher.min_realized_len == 3
    assert searcher.max_realized_len == 4
    assert {hit.match_len for hit in hits} == {3, 4}
    assert all(hit.match_mode == "resolved_sequence" for hit in hits)
    assert all(searcher.min_realized_len <= hit.match_len <= searcher.max_realized_len for hit in hits)


def test_seeded_bag_realized_length_bounds_sum_per_element_choices():
    searcher = PeptideSearcher(_queries("N[AD]CCCC"), bag_min_seed=3)
    references = ("NWCCCC", "GGWCCCC", "GGADCCCC")
    hits = [
        hit
        for reference in references
        for hit in searcher.search(_orfs_for(reference))
        if hit.pattern == "N[AD]CCCC" and hit.resolved_seq == reference
    ]

    assert searcher.min_realized_len == 6
    assert searcher.max_realized_len == 8
    assert {hit.match_len for hit in hits} == {6, 7, 8}
    assert any(hit.resolved_seq == "GGWCCCC" for hit in hits)
    assert "bag_resolved" in {hit.match_mode for hit in hits}
    assert all(searcher.min_realized_len <= hit.match_len <= searcher.max_realized_len for hit in hits)


def test_bag_min_seed_changes_only_bag_resolved_hits():
    pattern = "ACDEF[NPT]YK"
    queries = {pattern: ("ACDEFNPTYK",)}
    orfs = _orfs_for("MACDEFNPTYK") + _orfs_for("MACDEFPTNYK")

    broad_hits = PeptideSearcher(queries, bag_min_seed=3).search(orfs)
    narrow_hits = PeptideSearcher(queries, bag_min_seed=6).search(orfs)

    broad_exact = {
        (hit.query_sequence, hit.resolved_seq) for hit in broad_hits if hit.match_mode == "resolved_sequence"
    }
    narrow_exact = {
        (hit.query_sequence, hit.resolved_seq) for hit in narrow_hits if hit.match_mode == "resolved_sequence"
    }
    assert broad_exact == narrow_exact == {("ACDEFNPTYK", "ACDEFNPTYK")}

    broad_bag = {hit.resolved_seq for hit in broad_hits if hit.match_mode == "bag_resolved"}
    narrow_bag = {hit.resolved_seq for hit in narrow_hits if hit.match_mode == "bag_resolved"}
    assert {"ACDEFNPTYK", "ACDEFPTNYK"} <= broad_bag
    assert narrow_bag == set()


def test_structurally_subfloor_bag_searches_source_not_bracket_literal():
    pattern = "AD[NPT]CE"
    queries = {pattern: ("ADPTNCE",)}
    orfs = _orfs_for("MADPTNCEK") + _orfs_for("MADNPTCEK")

    hits = PeptideSearcher(queries, bag_min_seed=6).search(orfs)

    assert {(hit.query_sequence, hit.resolved_seq, hit.match_mode) for hit in hits if hit.pattern == pattern} == {
        ("ADPTNCE", "ADPTNCE", "resolved_sequence")
    }


def test_all_sequences_for_one_pattern_receive_exact_search():
    pattern = "ACDEF[NPT]YK"
    sequences = ("ACDEFNPTYK", "ACDEFPTNYK")
    orfs = _orfs_for("MACDEFNPTYK") + _orfs_for("MACDEFPTNYK")

    hits = PeptideSearcher({pattern: sequences}, bag_min_seed=8).search(orfs)

    assert {(hit.query_sequence, hit.resolved_seq) for hit in hits if hit.match_mode == "resolved_sequence"} == {
        (sequence, sequence) for sequence in sequences
    }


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
