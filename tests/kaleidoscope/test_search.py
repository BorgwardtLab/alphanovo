from collections import Counter

import pytest

from alphanovo.utils.anchor_bag_matcher import parse_pattern
from kaleidoscope.coordinate_map import build_personalized_chromosome
from kaleidoscope.orf import six_frame_orfs
from kaleidoscope.search import (
    PeptideSearcher,
    bag_variants,
    normalize_il,
    normalized_swaps,
    verify_pattern,
)


def _orfs_for(aa: str):
    from kaleidoscope.translate import CODON_TABLE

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
    s = PeptideSearcher({normalize_il("MACK")})
    hits = [h for h in s.search(orfs) if h.pattern == "MACK"]
    assert hits
    abs_start = hits[0].orf.aa_offset + hits[0].aa_start
    rp = hits[0].orf.locus.resolve(abs_start, 4)
    assert [r.pos for r in rp][:3] == [0, 1, 2]


def test_il_equivalence_matches():
    orfs = _orfs_for("MALCK")
    searcher = PeptideSearcher({"MAICK"})

    assert any(hit.pattern == "MAICK" and hit.resolved_seq == "MALCK" for hit in searcher.search(orfs))


def test_no_bag_pattern_matches_like_today_and_sets_resolved_seq():
    orfs = _orfs_for("MACKDEFGHIK")
    s = PeptideSearcher({"MACKDEFGHIK"})
    hits = [h for h in s.search(orfs) if h.resolved_seq == "MACKDEFGHIK"]
    assert hits and hits[0].pattern == "MACKDEFGHIK" and not hits[0].order_unverified


def test_bag_pattern_resolves_to_genome_order():
    orfs = _orfs_for("MACKPEPTIDEK")
    s = PeptideSearcher({"MACKPE[IPT]DEK"})  # bag {I,P,T}; genome spells PTI -> resolved PEPTIDE...
    hits = [h for h in s.search(orfs) if h.pattern == "MACKPE[IPT]DEK"]
    assert hits
    assert "PEPTIDE" in hits[0].resolved_seq
    assert not hits[0].order_unverified


def test_sub_floor_pattern_falls_back_flagged():
    # short anchors around a bag -> not searchable -> literal-order fallback, flagged
    orfs = _orfs_for("MACKADNCEK")
    s = PeptideSearcher({"AD[N]CE"})  # anchors "AD","CE" len 2: longest < 4 and < 3 spaced -> sub-floor
    hits = [h for h in s.search(orfs) if h.pattern == "AD[N]CE"]
    assert hits and hits[0].order_unverified
    assert "ADNCE" in hits[0].resolved_seq


def test_no_bag_isobaric_uses_full_swap_table():
    # AD <-> EG is a di-AA mass equivalence absent from the narrow N/Q set; the no-bag path must find it.
    orfs = _orfs_for("MACKEGFHIK")  # genome has EG where the prediction said AD
    s = PeptideSearcher({"MACKADFHIK"})
    assert any(h.pattern == "MACKADFHIK" and "EG" in h.resolved_seq for h in s.search(orfs))


def test_no_bag_search_supports_every_mass_equivalent_fragment():
    swaps = normalized_swaps()
    patterns = {f"M{original}K" for original, _replacement in swaps}
    references = {f"M{replacement}K" for _original, replacement in swaps}
    orfs = [orf for reference in references for orf in _orfs_for(reference) if orf.seq == reference]

    found = {(hit.pattern, hit.resolved_seq) for hit in PeptideSearcher(patterns).search(orfs)}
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
        hits = PeptideSearcher({pattern}).search(_orfs_for(reference))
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


def test_search_variable_length_bag_before_seed_anchor():
    # bag {N} BEFORE the seed anchor; genome spells it GG (N->GG, +1 length) -> must still match
    orfs = _orfs_for("MGGACDEFHIK")
    s = PeptideSearcher({"M[N]ACDEFHIK"})
    hits = [h for h in s.search(orfs) if h.pattern == "M[N]ACDEFHIK"]
    assert hits
    assert "GGACDEFHIK" in hits[0].resolved_seq
    assert not hits[0].order_unverified


def test_min_seed_routes_short_anchor_patterns_to_fallback():
    # genome spells the bag as PTN (NOT the literal NPT), so only seed-based genome-order
    # resolution can find it; the literal-order fallback (NPT) cannot.
    orfs6 = _orfs_for("MACDEFGPTNYK")  # longest anchor "ACDEFG" == 6
    s6 = PeptideSearcher({"ACDEFG[NPT]YK"}, min_seed=6)
    h6 = [h for h in s6.search(orfs6) if h.pattern == "ACDEFG[NPT]YK"]
    assert h6 and not h6[0].order_unverified and "PTN" in h6[0].resolved_seq

    # longest anchor "ACDEF" == 5 < min_seed=6 -> not seedable -> literal-"NPT" fallback -> misses PTN
    orfs5 = _orfs_for("MACDEFPTNYK")
    s5 = PeptideSearcher({"ACDEF[NPT]YK"}, min_seed=6)
    assert not [h for h in s5.search(orfs5) if h.pattern == "ACDEF[NPT]YK"]

    # default floor (4): the 5-mer anchor IS seedable -> genome-order resolution recovers it
    sdef = PeptideSearcher({"ACDEF[NPT]YK"})
    hdef = [h for h in sdef.search(orfs5) if h.pattern == "ACDEF[NPT]YK"]
    assert hdef and not hdef[0].order_unverified


def test_realized_length_bounds_cover_plain_variable_length_swaps():
    for pattern, references in (("AD", ("W", "AD")), ("N", ("N", "GG"))):
        searcher = PeptideSearcher({pattern})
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
    searcher = PeptideSearcher({"N[N]C"})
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
    assert all(hit.order_unverified for hit in hits)
    assert all(searcher.min_realized_len <= hit.match_len <= searcher.max_realized_len for hit in hits)


def test_seeded_bag_realized_length_bounds_sum_per_element_choices():
    searcher = PeptideSearcher({"N[AD]CCCC"})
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
    assert all(not hit.order_unverified for hit in hits)
    assert all(searcher.min_realized_len <= hit.match_len <= searcher.max_realized_len for hit in hits)
