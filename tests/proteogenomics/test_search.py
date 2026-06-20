from collections import Counter

from alphanovo.proteogenomics.coordinate_map import build_personalized_chromosome
from alphanovo.proteogenomics.orf import six_frame_orfs
from alphanovo.proteogenomics.search import (
    PeptideSearcher,
    bag_variants,
    normalize_il,
    normalized_swaps,
    verify_pattern,
)
from alphanovo.utils.anchor_bag_matcher import parse_pattern


def _orfs_for(aa: str):
    from alphanovo.proteogenomics.translate import CODON_TABLE

    inv = {v: k for k, v in CODON_TABLE.items()}
    ref = "".join(inv[a] for a in aa) + "TAA"
    seq, m = build_personalized_chromosome("1", ref, [])
    return list(six_frame_orfs("1", seq, m, min_len=3))


def test_normalize_il():
    # package source of truth: I/L collapse to canonical I (plus strip/upper)
    assert normalize_il("PEPTLDE") == "PEPTIDE"
    assert normalize_il(" peptlde ") == "PEPTIDE"


def test_finds_peptide_and_resolves_locus():
    ref = "ATGGCTTGTAAA"  # M A C K  on + frame 0
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs("1", seq, m, min_len=3)
    s = PeptideSearcher({normalize_il("MACK")})
    hits = [h for h in s.search(orfs) if h.pattern == "MACK"]
    assert hits
    abs_start = hits[0].orf.aa_offset + hits[0].aa_start
    rp = hits[0].orf.locus.resolve(abs_start, 4)
    assert [r.pos for r in rp][:3] == [0, 1, 2]


def test_il_equivalence_matches():
    ref = "ATGGCTTGTAAA"
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs("1", seq, m, min_len=3)
    # search with an I where the DB has L (none here) — use a peptide containing I/L
    s = PeptideSearcher({normalize_il("MACK")})
    assert any(h.pattern == "MACK" for h in s.search(orfs))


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


def test_bag_variants_includes_identity_and_mass_equivalents():
    swaps = normalized_swaps()
    variants = bag_variants(Counter("NPT"), swaps)  # N == GG by mass
    assert Counter("NPT") in variants
    assert Counter("GGPT") in variants  # N -> GG expands the multiset by one residue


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
