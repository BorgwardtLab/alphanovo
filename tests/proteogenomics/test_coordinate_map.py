import pytest

from alphanovo.proteogenomics.coordinate_map import (
    Block,
    CoordinateMap,
    RefPos,
    build_personalized_chromosome,
)
from alphanovo.proteogenomics.variants import SmallVariant


def make_map() -> CoordinateMap:
    # personalized: [match ref0..3) , SNV at ref3 (id rs1), match ref4..6),
    #               insertion of 2 bp (id rsIns) after ref6, match ref6..8)
    blocks = [
        Block(p_start=0, length=3, ref_chrom="1", ref_start=0, kind="match", variant_id=None),
        Block(p_start=3, length=1, ref_chrom="1", ref_start=3, kind="match", variant_id="rs1"),
        Block(p_start=4, length=2, ref_chrom="1", ref_start=4, kind="match", variant_id=None),
        Block(p_start=6, length=2, ref_chrom="1", ref_start=-1, kind="ins", variant_id="rsIns"),
        Block(p_start=8, length=2, ref_chrom="1", ref_start=6, kind="match", variant_id=None),
    ]
    return CoordinateMap(chrom="1", blocks=blocks)


def test_match_position_maps_to_ref():
    m = make_map()
    assert m.personalized_to_ref(0) == RefPos("1", 0, None, False)
    assert m.personalized_to_ref(2) == RefPos("1", 2, None, False)


def test_snv_carries_variant_id():
    m = make_map()
    assert m.personalized_to_ref(3) == RefPos("1", 3, "rs1", False)


def test_position_after_snv_continues_ref():
    m = make_map()
    assert m.personalized_to_ref(4) == RefPos("1", 4, None, False)


def test_inserted_base_has_no_ref_pos():
    m = make_map()
    assert m.personalized_to_ref(6) == RefPos("1", -1, "rsIns", True)
    assert m.personalized_to_ref(7) == RefPos("1", -1, "rsIns", True)


def test_position_after_insertion_resumes_ref():
    m = make_map()
    assert m.personalized_to_ref(8) == RefPos("1", 6, None, False)


def test_out_of_range_raises():
    m = make_map()
    with pytest.raises(IndexError):
        m.personalized_to_ref(10)


def test_snv_changes_base_and_records_id():
    ref = "AAAACCCC"
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant("1", 3, "A", "G", "v1")])
    assert seq == "AAAGCCCC"
    assert m.personalized_to_ref(3) == RefPos("1", 3, "v1", False)


def test_insertion_lengthens_and_maps_inserted():
    ref = "AACC"
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant("1", 2, "", "TT", "v2")])
    assert seq == "AATTCC"
    assert m.personalized_to_ref(2).is_inserted
    assert m.personalized_to_ref(4) == RefPos("1", 2, None, False)


def test_deletion_shortens_and_attributes_junction_base():
    ref = "AAGAACC"
    # delete the two A at 0-based 3,4 (anchor G at 2)
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant("1", 3, "AA", "", "v3")])
    assert seq == "AAGCC"
    # personalized pos 3 is reference 'C' (ref index 5) and carries the deletion id so a
    # peptide spanning the frameshift junction is attributable
    assert m.personalized_to_ref(3) == RefPos("1", 5, "v3", False)
    assert m.personalized_to_ref(4) == RefPos("1", 6, None, False)


def test_delins_unequal_length_decomposes_to_del_plus_ins():
    ref = "AATTCC"
    # REF "TT" (ref 2,3) -> ALT "G": a 2->1 substitution
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant("1", 2, "TT", "G", "v4")])
    assert seq == "AAGCC"
    # the replacement base is inserted (carries v4, no spurious ref coord); next base resumes ref 4
    assert m.personalized_to_ref(2) == RefPos("1", -1, "v4", True)
    assert m.personalized_to_ref(3) == RefPos("1", 4, None, False)


def test_overlapping_variants_skipped():
    ref = "AAAA"
    vs = [SmallVariant("1", 1, "AA", "", "a"), SmallVariant("1", 2, "A", "G", "b")]
    seq, _ = build_personalized_chromosome("1", ref, vs)
    assert seq == "AA"  # 2-base deletion at ref 1,2 applied; overlapping SNV at ref 2 skipped
