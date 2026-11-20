import pytest

from experiments.plasma.figures.cdr_example import build_cdr_evidence


@pytest.fixture
def example():
    return {
        "alignment_sequence": "A" * 46 + "PLIYSNNQR" + "CCCC",
        "peptide_start": 46,
        "peptide_end": 55,
        "dia_sequence": "PIIYSNDQR",
        "matched_spelling": "PLIYSNNQR",
        "match_layer": "mass_equivalent",
    }


@pytest.mark.parametrize(
    ("dia_sequence", "match_layer", "offsets"),
    [
        ("PLIYSNNQR", "exact", []),
        ("PIIYSNNQR", "il_equivalent", []),
        ("PIIYSNDQR", "mass_equivalent", [6]),
        ("PIIYSDDQR", "mass_equivalent", [5, 6]),
    ],
)
def test_residue_differences_preserve_source_and_report_ordered_non_il_positions(
    example, dia_sequence, match_layer, offsets
):
    example.update(dia_sequence=dia_sequence, match_layer=match_layer)
    original = example.copy()

    assert build_cdr_evidence.residue_differences(example) == [
        {
            "peptide_offset": offset,
            "airr_position": 46 + offset,
            "airr_residue": "N",
            "dia_residue": "D",
        }
        for offset in offsets
    ]
    assert example == original


@pytest.mark.parametrize(
    ("dia_sequence", "matched_spelling", "match_layer"),
    [
        ("PIIYSNNQR", "PLIYSNDQR", "mass_equivalent"),
        ("PIIYSNEQR", "PLIYSNNQR", "mass_equivalent"),
        ("PIIYSDNQR", "PLIYSNDQR", "mass_equivalent"),
        ("PIIYSNDQR", "PLIYSNNQR", "exact"),
        ("PIIYSNDQR", "PLIYSNNQR", "il_equivalent"),
        ("PIIYSNDQR", "PLIYSNNQR", ""),
        ("PIIYSNDQR", "PLIYSNNQR", None),
    ],
    ids=["reverse_change", "other_residue", "transposition", "exact", "il", "empty_method", "null_method"],
)
def test_residue_differences_reject_unsupported_changes(example, dia_sequence, matched_spelling, match_layer):
    example.update(
        alignment_sequence="A" * 46 + matched_spelling + "CCCC",
        dia_sequence=dia_sequence,
        matched_spelling=matched_spelling,
        match_layer=match_layer,
    )

    with pytest.raises(ValueError):
        build_cdr_evidence.residue_differences(example)


@pytest.mark.parametrize(
    "updates",
    [
        {"peptide_start": -1},
        {"peptide_end": 60},
        {"peptide_start": 55},
        {"peptide_start": 56},
        {"peptide_end": 54},
        {"dia_sequence": "PIIYSNDQ"},
        {"matched_spelling": "PIIYSNNQR"},
    ],
    ids=["negative_start", "past_end", "empty_span", "reversed_span", "short_span", "short_dia", "nonliteral_span"],
)
def test_residue_differences_require_consistent_literal_source_coordinates(example, updates):
    example.update(updates)

    with pytest.raises(ValueError):
        build_cdr_evidence.residue_differences(example)


def test_residue_differences_require_recorded_method_for_substitution(example):
    del example["match_layer"]

    with pytest.raises((KeyError, ValueError)):
        build_cdr_evidence.residue_differences(example)
