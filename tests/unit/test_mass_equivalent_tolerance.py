import pytest

from alphanovo.utils.mass_equivalent import (
    MassEquivalentSearchOptions,
    find_mass_equivalent_matches,
    peptide_neutral_mass,
    swap_table_for_precursor,
)

ISOBARIC = (("Q", "AG"), ("N", "GG"))
SEPARABLE = (("R", "GV"), ("W", "GE"))


def test_isobaric_pairs_survive_every_tolerance() -> None:
    for ppm in (0.1, 5.0, 50.0):
        table = swap_table_for_precursor(1342.0, tolerance_ppm=ppm)
        for original, replacement in ISOBARIC:
            assert replacement in table[original]


def test_separable_pairs_drop_out_as_the_tolerance_tightens() -> None:
    loose = swap_table_for_precursor(1342.0, tolerance_ppm=50.0)
    tight = swap_table_for_precursor(1342.0, tolerance_ppm=5.0)

    for original, replacement in SEPARABLE:
        assert replacement in loose[original]
        assert replacement not in tight.get(original, ())


@pytest.mark.parametrize(("original", "replacement"), SEPARABLE)
def test_the_same_pair_is_ambiguous_on_a_heavy_peptide_and_not_a_light_one(original: str, replacement: str) -> None:
    assert replacement in swap_table_for_precursor(2500.0, tolerance_ppm=10.0)[original]
    assert replacement not in swap_table_for_precursor(800.0, tolerance_ppm=10.0).get(original, ())


def test_zero_tolerance_preserves_isobaric_and_deamidation_replacements() -> None:
    table = swap_table_for_precursor(1342.0, tolerance_ppm=0.0)

    assert all(replacement in table[original] for original, replacement in ISOBARIC)
    assert all(replacement not in table.get(original, ()) for original, replacement in SEPARABLE)
    assert "N" in table["D"]
    assert "Q" in table["E"]
    assert "D" not in table.get("N", ())
    assert "E" not in table.get("Q", ())


def test_zero_precursor_mass_is_rejected() -> None:
    with pytest.raises(AssertionError, match="positive mass"):
        swap_table_for_precursor(0.0)


def test_neutral_mass_normalizes_case_whitespace_and_il() -> None:
    assert peptide_neutral_mass(" peptldek ") == peptide_neutral_mass("PEPTIDEK")


@pytest.mark.parametrize(("peptide", "matched"), [(" agar ", False), ("AAAAAAAAAAAAAAAAAAAAR", True)])
def test_fasta_search_applies_tolerance_to_the_normalized_peptide(peptide, matched) -> None:
    reference = peptide.strip().upper().replace("R", "GV")

    explained = find_mass_equivalent_matches(
        {peptide},
        {"reference": f"XX{reference}XX"},
        options=MassEquivalentSearchOptions(chunk_size=1),
    )

    assert explained == ({peptide} if matched else set())


def test_tolerance_search_preserves_composed_directional_deamidation() -> None:
    explained = find_mass_equivalent_matches(
        {"VEIIANDQGDR"},
        {"reference": "XXVEIIANNQGNRXX"},
        options=MassEquivalentSearchOptions(max_substitutions=2),
    )

    assert explained == {"VEIIANDQGDR"}
