import pytest

from kaleidoscope.coordinate_map import RefPos
from kaleidoscope.variant_paths import (
    PATHS_PER_ANCHOR_MAX,
    enumerate_variant_paths,
    genome_sequence_variants,
)
from kaleidoscope.variants import SmallVariant


def _sequences(reference: str, variants: list[SmallVariant]) -> list[tuple[str, str]]:
    paths = enumerate_variant_paths(
        reference,
        genome_sequence_variants("1", variants),
        flank=len(reference),
        position_at=lambda position: RefPos("1", position, None, is_inserted=False),
    )
    return sorted((path.anchor_id, path.sequence) for path in paths)


def test_two_variants_emit_three_nonreference_branches():
    paths = _sequences(
        "AAAA",
        [
            SmallVariant(1, "A", "C", "v1"),
            SmallVariant(2, "A", "G", "v2"),
        ],
    )

    assert paths == [
        ("v1", "ACAA"),
        ("v1", "ACGA"),
        ("v2", "AAGA"),
    ]


def test_overlapping_variants_are_alternative_not_stacked():
    paths = _sequences(
        "AAAA",
        [
            SmallVariant(1, "AA", "", "deletion"),
            SmallVariant(2, "A", "G", "snv"),
        ],
    )

    assert paths == [
        ("deletion", "AA"),
        ("snv", "AAGA"),
    ]


def test_same_boundary_insertions_are_mutually_exclusive_alt_branches():
    paths = _sequences(
        "AAAA",
        [
            SmallVariant(0, "A", "T", "upstream"),
            SmallVariant(1, "", "C", "ins-c"),
            SmallVariant(1, "", "G", "ins-g"),
        ],
    )

    assert paths == [
        ("ins-c", "ACAAA"),
        ("ins-g", "AGAAA"),
        ("upstream", "TAAA"),
        ("upstream", "TCAAA"),
        ("upstream", "TGAAA"),
    ]


def test_terminal_insertion_is_owned_by_the_final_window():
    paths = list(
        enumerate_variant_paths(
            "ATG",
            genome_sequence_variants("1", [SmallVariant(3, "", "AAA", "terminal")]),
            flank=3,
            position_at=lambda position: RefPos("1", position, None, is_inserted=False),
            owned_start=0,
            owned_end=3,
        )
    )

    assert [(path.sequence, path.axis_length) for path in paths] == [("ATGAAA", 6)]


def test_frameshifting_path_reports_personalized_axis_length():
    paths = list(
        enumerate_variant_paths(
            "ATG",
            genome_sequence_variants("1", [SmallVariant(1, "", "A", "insertion")]),
            flank=3,
            position_at=lambda position: RefPos("1", position, None, is_inserted=False),
        )
    )

    assert paths[0].axis_length == 4


def _ref(pos: int, variant_id: str | None = None, *, inserted: bool = False, spans: tuple = ()) -> RefPos:
    return RefPos("1", pos, variant_id, inserted, spans)


MIXED_REFERENCE = "ACGTACGTACGTACGTACGT"
MIXED_VARIANTS = [
    SmallVariant(2, "G", "T", "snv1"),
    SmallVariant(5, "C", "A", "snv2"),
    SmallVariant(8, "", "TT", "ins1"),
    SmallVariant(11, "TA", "", "del1"),
    SmallVariant(15, "TA", "", "ovl_del"),
    SmallVariant(16, "A", "G", "ovl_snv"),
]
DEL1_SPAN = (("del1", 11, 13),)
OVL_DEL_SPAN = (("ovl_del", 15, 17),)

# Captured from the eager implementation that materialized one RefPos per reference base, before
# PositionMap became segment based.  Every path of the fixture is listed with its full resolved
# position list, so a lazy map that drifts by a single base, variant id, or deletion span fails.
MIXED_EXPECTED = [
    ("snv1", "ACTTACG", 0, 20, [_ref(0), _ref(1), _ref(2, "snv1"), _ref(3), _ref(4), _ref(5), _ref(6)]),
    ("snv1", "ACTTAAG", 0, 20, [_ref(0), _ref(1), _ref(2, "snv1"), _ref(3), _ref(4), _ref(5, "snv2"), _ref(6)]),
    (
        "snv2",
        "CGTAAGTAC",
        1,
        20,
        [_ref(1), _ref(2), _ref(3), _ref(4), _ref(5, "snv2"), _ref(6), _ref(7), _ref(8), _ref(9)],
    ),
    (
        "snv2",
        "CGTAAGTTT",
        1,
        22,
        [
            _ref(1),
            _ref(2),
            _ref(3),
            _ref(4),
            _ref(5, "snv2"),
            _ref(6),
            _ref(7),
            _ref(8, "ins1", inserted=True),
            _ref(8, "ins1", inserted=True),
        ],
    ),
    (
        "ins1",
        "ACGTTTACGT",
        4,
        22,
        [
            _ref(4),
            _ref(5),
            _ref(6),
            _ref(7),
            _ref(8, "ins1", inserted=True),
            _ref(8, "ins1", inserted=True),
            _ref(8),
            _ref(9),
            _ref(10),
            _ref(11),
        ],
    ),
    (
        "ins1",
        "ACGTTTACGC",
        4,
        20,
        [
            _ref(4),
            _ref(5),
            _ref(6),
            _ref(7),
            _ref(8, "ins1", inserted=True),
            _ref(8, "ins1", inserted=True),
            _ref(8),
            _ref(9),
            _ref(10),
            _ref(13, spans=DEL1_SPAN),
        ],
    ),
    (
        "del1",
        "TACGCGTA",
        7,
        18,
        [_ref(7), _ref(8), _ref(9), _ref(10), _ref(13, spans=DEL1_SPAN), _ref(14), _ref(15), _ref(16)],
    ),
    (
        "del1",
        "TACGCGTG",
        7,
        18,
        [_ref(7), _ref(8), _ref(9), _ref(10), _ref(13, spans=DEL1_SPAN), _ref(14), _ref(15), _ref(16, "ovl_snv")],
    ),
    (
        "del1",
        "TACGCGCG",
        7,
        16,
        [
            _ref(7),
            _ref(8),
            _ref(9),
            _ref(10),
            _ref(13, spans=DEL1_SPAN),
            _ref(14),
            _ref(17, spans=OVL_DEL_SPAN),
            _ref(18),
        ],
    ),
    (
        "ovl_del",
        "TACGCGT",
        11,
        18,
        [_ref(11), _ref(12), _ref(13), _ref(14), _ref(17, spans=OVL_DEL_SPAN), _ref(18), _ref(19)],
    ),
    (
        "ovl_snv",
        "ACGTGCGT",
        12,
        20,
        [_ref(12), _ref(13), _ref(14), _ref(15), _ref(16, "ovl_snv"), _ref(17), _ref(18), _ref(19)],
    ),
]


def _mixed_paths(counter: list[int] | None = None):
    def position_at(position: int) -> RefPos:
        if counter is not None:
            counter[0] += 1
        return RefPos("1", position, None, is_inserted=False)

    return list(
        enumerate_variant_paths(
            MIXED_REFERENCE,
            genome_sequence_variants("1", MIXED_VARIANTS),
            flank=4,
            position_at=position_at,
        )
    )


def test_lazy_position_map_resolves_exactly_what_the_eager_map_held():
    paths = _mixed_paths()

    resolved = [
        (
            path.anchor_id,
            path.sequence,
            path.axis_start,
            path.axis_length,
            [path.coordinate_map.personalized_to_ref(i) for i in range(len(path.sequence))],
        )
        for path in paths
    ]

    assert resolved == MIXED_EXPECTED


def test_position_map_rejects_positions_outside_the_path():
    path = _mixed_paths()[0]

    with pytest.raises(IndexError, match=r"path position 7 out of range \[0,7\)"):
        path.coordinate_map.personalized_to_ref(len(path.sequence))
    with pytest.raises(IndexError, match=r"path position -1 out of range \[0,7\)"):
        path.coordinate_map.personalized_to_ref(-1)


def test_enumeration_builds_no_reference_positions_until_they_are_resolved():
    """Reference bases stay unresolved: only substituted and inserted bases cost a ``RefPos``."""
    counter = [0]
    paths = _mixed_paths(counter)
    enumerated_calls = counter[0]

    total_bases = sum(len(path.sequence) for path in paths)
    for path in paths:
        for i in range(len(path.sequence)):
            path.coordinate_map.personalized_to_ref(i)

    assert enumerated_calls < total_bases // 5
    assert counter[0] > enumerated_calls


def test_reversed_map_mirrors_the_forward_map_for_the_decoy_track():
    paths = _mixed_paths()

    for path in paths:
        forward = [path.coordinate_map.personalized_to_ref(i) for i in range(len(path.sequence))]
        decoy = path.coordinate_map.reversed()
        assert [decoy.personalized_to_ref(i) for i in range(len(path.sequence))] == forward[::-1]

    spanning = next(path for path in paths if path.sequence == "TACGCGCG")
    decoy = spanning.coordinate_map.reversed()
    assert [decoy.personalized_to_ref(i) for i in range(8)] == [
        _ref(18),
        _ref(17, spans=OVL_DEL_SPAN),
        _ref(14),
        _ref(13, spans=DEL1_SPAN),
        _ref(10),
        _ref(9),
        _ref(8),
        _ref(7),
    ]


def test_reversed_axis_returns_the_triple_the_decoy_track_translates():
    """The reversed sequence, its map, and the offset the flip puts it at on the full axis."""
    for path in _mixed_paths():
        sequence, coordinate_map, axis_start = path.reversed_axis()

        assert sequence == path.sequence[::-1]
        assert axis_start == path.axis_length - path.axis_start - len(path.sequence)
        # A decoy covers the target's genomic coordinates in the opposite order.
        forward = [path.coordinate_map.personalized_to_ref(i) for i in range(len(path.sequence))]
        assert [coordinate_map.personalized_to_ref(i) for i in range(len(sequence))] == forward[::-1]

    spanning = next(path for path in _mixed_paths() if path.sequence == "TACGCGCG")
    # axis_start 7, length 8 on a 16-base axis: one base remains to the right of the target, so the
    # decoy starts one base from the left.
    assert spanning.reversed_axis()[2] == 1


# Captured from the recursive traversal, which explored the REF branch of every downstream
# variant before its ALT branch.  Six mutually reachable variants give one anchor 2**5 paths;
# the iterative worklist must reproduce this order frame for frame.
PRE_ORDER_SEQUENCES = [
    "AACAAAAAAAAAAAAA",
    "AACAAAAAAAAATAAA",
    "AACAAAAAAAGAAAAA",
    "AACAAAAAAAGATAAA",
    "AACAAAAACAAAAAAA",
    "AACAAAAACAAATAAA",
    "AACAAAAACAGAAAAA",
    "AACAAAAACAGATAAA",
    "AACAAATAAAAAAAAA",
    "AACAAATAAAAATAAA",
    "AACAAATAAAGAAAAA",
    "AACAAATAAAGATAAA",
    "AACAAATACAAAAAAA",
    "AACAAATACAAATAAA",
    "AACAAATACAGAAAAA",
    "AACAAATACAGATAAA",
    "AACAGAAAAAAAAAAA",
    "AACAGAAAAAAATAAA",
    "AACAGAAAAAGAAAAA",
    "AACAGAAAAAGATAAA",
    "AACAGAAACAAAAAAA",
    "AACAGAAACAAATAAA",
    "AACAGAAACAGAAAAA",
    "AACAGAAACAGATAAA",
    "AACAGATAAAAAAAAA",
    "AACAGATAAAAATAAA",
    "AACAGATAAAGAAAAA",
    "AACAGATAAAGATAAA",
    "AACAGATACAAAAAAA",
    "AACAGATACAAATAAA",
    "AACAGATACAGAAAAA",
    "AACAGATACAGATAAA",
]


def test_iterative_traversal_keeps_the_recursive_pre_order():
    variants = [
        SmallVariant(2, "A", "C", "b0"),
        SmallVariant(4, "A", "G", "b1"),
        SmallVariant(6, "A", "T", "b2"),
        SmallVariant(8, "A", "C", "b3"),
        SmallVariant(10, "A", "G", "b4"),
        SmallVariant(12, "A", "T", "b5"),
    ]

    paths = list(
        enumerate_variant_paths(
            "A" * 16,
            genome_sequence_variants("1", variants),
            flank=16,
            position_at=lambda position: RefPos("1", position, None, is_inserted=False),
            owned_start=0,
            owned_end=3,
        )
    )

    assert [path.sequence for path in paths] == PRE_ORDER_SEQUENCES
    assert {path.anchor_id for path in paths} == {"b0"}


def test_dense_cluster_is_capped_and_the_truncation_is_logged(caplog):
    variants = [SmallVariant(position, "A", "C", f"c{i}") for i, position in enumerate(range(2, 30, 2))]

    paths = list(
        enumerate_variant_paths(
            "A" * 40,
            genome_sequence_variants("chr7", variants),
            flank=40,
            position_at=lambda position: RefPos("chr7", position, None, is_inserted=False),
            owned_start=0,
            owned_end=3,
        )
    )

    assert len(paths) == PATHS_PER_ANCHOR_MAX
    assert len({path.sequence for path in paths}) == PATHS_PER_ANCHOR_MAX
    assert f"hit the {PATHS_PER_ANCHOR_MAX}-path ceiling for anchor c0 on chr7" in caplog.text
    assert "unexplored REF/ALT branches were dropped" in caplog.text


def test_sparse_cluster_stays_below_the_cap_and_logs_nothing(caplog):
    variants = [SmallVariant(position, "A", "C", f"s{i}") for i, position in enumerate(range(2, 12, 2))]

    paths = list(
        enumerate_variant_paths(
            "A" * 40,
            genome_sequence_variants("chr7", variants),
            flank=40,
            position_at=lambda position: RefPos("chr7", position, None, is_inserted=False),
            owned_start=0,
            owned_end=3,
        )
    )

    assert len(paths) == 16
    assert "ceiling" not in caplog.text
