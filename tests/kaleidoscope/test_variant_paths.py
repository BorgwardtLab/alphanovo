from kaleidoscope.coordinate_map import RefPos
from kaleidoscope.variant_paths import enumerate_variant_paths, genome_sequence_variants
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
