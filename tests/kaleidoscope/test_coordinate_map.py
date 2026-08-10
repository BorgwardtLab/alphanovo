import pytest

from kaleidoscope.coordinate_map import (
    Block,
    CoordinateMap,
    CoordinateView,
    RefPos,
    build_personalized_chromosome,
    overlapping_variant_ids,
)
from kaleidoscope.variants import SmallVariant


def make_map() -> CoordinateMap:
    # personalized: [match ref0..3) , SNV at ref3 (id rs1), match ref4..6),
    #               insertion of 2 bp (id rsIns) after ref6, match ref6..8)
    blocks = [
        Block(p_start=0, length=3, ref_chrom="1", ref_start=0, kind="match", variant_id=None),
        Block(p_start=3, length=1, ref_chrom="1", ref_start=3, kind="match", variant_id="rs1"),
        Block(p_start=4, length=2, ref_chrom="1", ref_start=4, kind="match", variant_id=None),
        Block(p_start=6, length=2, ref_chrom="1", ref_start=6, kind="ins", variant_id="rsIns"),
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


def test_inserted_base_maps_to_event_site():
    m = make_map()
    assert m.personalized_to_ref(6) == RefPos("1", 6, "rsIns", True)
    assert m.personalized_to_ref(7) == RefPos("1", 6, "rsIns", True)


def test_position_after_insertion_resumes_ref():
    m = make_map()
    assert m.personalized_to_ref(8) == RefPos("1", 6, None, False)


def test_out_of_range_raises():
    m = make_map()
    with pytest.raises(IndexError):
        m.personalized_to_ref(10)


def test_snv_changes_base_and_records_id():
    ref = "AAAACCCC"
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant(3, "A", "G", "v1")])
    assert seq == "AAAGCCCC"
    assert m.personalized_to_ref(3) == RefPos("1", 3, "v1", False)


def test_insertion_lengthens_and_maps_inserted():
    ref = "AACC"
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant(2, "", "TT", "v2")])
    assert seq == "AATTCC"
    assert m.personalized_to_ref(2).is_inserted
    assert m.personalized_to_ref(4) == RefPos("1", 2, None, False)


def test_deletion_is_attributed_only_when_the_resolved_path_crosses_it():
    ref = "AAGAACC"
    seq, coordinate_map = build_personalized_chromosome("1", ref, [SmallVariant(3, "AA", "", "v3")])
    assert seq == "AAGCC"

    junction = coordinate_map.personalized_to_ref(3)
    assert junction == RefPos("1", 5, None, False, (("v3", 3, 5),))
    assert overlapping_variant_ids([coordinate_map.personalized_to_ref(i) for i in range(3, 5)]) == []
    assert overlapping_variant_ids([coordinate_map.personalized_to_ref(i) for i in range(2, 5)]) == ["v3"]


def test_delins_unequal_length_decomposes_to_del_plus_ins():
    ref = "AATTCC"
    # REF "TT" (ref 2,3) -> ALT "G": a 2->1 substitution
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant(2, "TT", "G", "v4")])
    assert seq == "AAGCC"
    # the replacement base maps to the replacement event and remains distinguishable as inserted.
    assert m.personalized_to_ref(2) == RefPos("1", 2, "v4", True, (("v4", 2, 4),))
    assert m.personalized_to_ref(3) == RefPos("1", 4, None, False, (("v4", 2, 4),))


def test_overlapping_variants_skipped():
    ref = "AAAA"
    vs = [SmallVariant(1, "AA", "", "a"), SmallVariant(2, "A", "G", "b")]
    seq, _ = build_personalized_chromosome("1", ref, vs)
    assert seq == "AA"  # 2-base deletion at ref 1,2 applied; overlapping SNV at ref 2 skipped


def test_clustered_insertion_and_snv_at_same_pos_both_applied():
    # zero-width insertion span (before ref5) does NOT overlap the SNV span (ref5): apply both.
    ref = "AAAACAGGGG"
    vs = [SmallVariant(5, "", "TT", "ins1"), SmallVariant(5, "A", "G", "snv1")]
    seq, m = build_personalized_chromosome("1", ref, vs)
    assert seq == "AAAACTTGGGGG"  # insertion no longer silently dropped
    assert m.personalized_to_ref(5).is_inserted and m.personalized_to_ref(5).variant_id == "ins1"


def test_same_boundary_insertions_are_alternative_personalizations():
    ref = "AAAACAGGGG"
    variants = [
        SmallVariant(5, "", "CC", "insertion-b"),
        SmallVariant(5, "", "TT", "insertion-a"),
        SmallVariant(5, "A", "G", "snv"),
    ]

    sequence, coordinate_map = build_personalized_chromosome("1", ref, variants)

    assert sequence == "AAAACTTGGGGG"
    assert coordinate_map.personalized_to_ref(5).variant_id == "insertion-a"
    assert coordinate_map.personalized_to_ref(7).variant_id == "snv"


def test_deletion_junction_and_adjacent_snv_remain_distinct():
    ref = "AAAACCCC"
    vs = [SmallVariant(3, "AC", "", "del1"), SmallVariant(5, "C", "G", "snv1")]
    seq, coordinate_map = build_personalized_chromosome("1", ref, vs)
    assert seq == "AAAGCC"

    junction = coordinate_map.personalized_to_ref(3)
    assert junction.variant_id == "snv1"
    assert junction.deletion_spans == (("del1", 3, 5),)
    path = [coordinate_map.personalized_to_ref(i) for i in range(2, 5)]
    assert overlapping_variant_ids(path) == ["del1", "snv1"]


def test_two_adjacent_deletions_both_attributed():
    ref = "AAAACCCCGG"
    vs = [SmallVariant(3, "AC", "", "del1"), SmallVariant(5, "CC", "", "del2")]
    seq, m = build_personalized_chromosome("1", ref, vs)
    assert seq == "AAACGG"
    path = [m.personalized_to_ref(i) for i in range(len(seq))]
    assert overlapping_variant_ids(path) == ["del1", "del2"]


def test_ref_to_personalized_maps_through_indel():
    ref = "ATGGCTTGTAAA"
    seq, m = build_personalized_chromosome("1", ref, [SmallVariant(2, "", "TT", "ins1")])
    # reference base 5 sits after the 2-bp insertion -> personalized index 7
    assert m.ref_to_personalized(5) == 7
    assert seq[7] == ref[5]
    # a deleted reference base has no personalized index
    _, md = build_personalized_chromosome("1", ref, [SmallVariant(3, "GC", "", "del1")])
    assert md.ref_to_personalized(3) is None


def test_reference_boundaries_include_insertions_at_start_not_end():
    seq, coordinate_map = build_personalized_chromosome("1", "AACC", [SmallVariant(2, "", "TT", "ins")])

    start = coordinate_map.ref_boundary_to_personalized(2)
    end = coordinate_map.ref_boundary_to_personalized(3)

    assert seq[start:end] == "TTC"


def test_coordinate_view_maps_forward_and_reversed_slices():
    coordinate_map = make_map()

    forward = CoordinateView(coordinate_map, start=1, length=4)
    reverse = CoordinateView(coordinate_map, start=1, length=4, reverse=True)

    assert forward.personalized_to_ref(0) == coordinate_map.personalized_to_ref(1)
    assert reverse.personalized_to_ref(0) == coordinate_map.personalized_to_ref(4)
    assert reverse.personalized_to_ref(3) == coordinate_map.personalized_to_ref(1)


def test_reference_allele_must_match_fasta():
    with pytest.raises(ValueError, match=r"v1.*REF.*1:4"):
        build_personalized_chromosome("1", "AAAACCCC", [SmallVariant(3, "T", "G", "v1")])
