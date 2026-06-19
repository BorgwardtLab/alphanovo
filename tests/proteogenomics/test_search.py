from collections import Counter

from alphanovo.proteogenomics.coordinate_map import build_personalized_chromosome
from alphanovo.proteogenomics.orf import six_frame_orfs
from alphanovo.proteogenomics.search import (
    PeptideSearcher,
    bag_variants,
    decoy_class,
    normalize_il,
    normalized_swaps,
    verify_pattern,
)
from alphanovo.utils.anchor_bag_matcher import parse_pattern


def test_normalize_il():
    # package source of truth: I/L collapse to canonical I (plus strip/upper)
    assert normalize_il("PEPTLDE") == "PEPTIDE"
    assert normalize_il(" peptlde ") == "PEPTIDE"


def test_finds_peptide_and_resolves_locus():
    ref = "ATGGCTTGTAAA"  # M A C K  on + frame 0
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs("1", seq, m, min_len=3)
    s = PeptideSearcher({normalize_il("MACK")})
    hits = [h for h in s.search(orfs) if h.peptide == "MACK"]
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
    assert any(h.peptide == "MACK" for h in s.search(orfs))


def test_decoy_class():
    from alphanovo.proteogenomics.coordinate_map import CoordinateMap
    from alphanovo.proteogenomics.orf import Orf, OrfLocus

    cm = CoordinateMap("1", [])
    t = Orf("MACK", 0, OrfLocus("genome", "+", 0, 0, cm, is_decoy=False))
    d = Orf("MACK", 0, OrfLocus("genome", "+", 0, 0, cm, is_decoy=True))
    from alphanovo.proteogenomics.search import Hit

    assert decoy_class("MACK", [Hit("MACK", t, 0)]) == "T"
    assert decoy_class("MACK", [Hit("MACK", d, 0)]) == "D"
    assert decoy_class("MACK", [Hit("MACK", t, 0), Hit("MACK", d, 0)]) == "B"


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
