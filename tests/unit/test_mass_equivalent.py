import pytest

from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    build_variant_index,
    generate_modified_mass_equivalent_variants,
    group_mass_equivalent,
)
from alphanovo.utils.peptides import normalize_peptide_sequence


def test_single_cam_site_expands_to_cg_and_gc() -> None:
    variants = generate_modified_mass_equivalent_variants("PEP[Carbamidomethyl@C]IDE")

    assert variants == {"PEPCGIDE", "PEPGCIDE"}


def test_modified_cam_sites_expand_independently() -> None:
    variants = generate_modified_mass_equivalent_variants("A[Carbamidomethyl@C]D[Carbamidomethyl@C]E")

    assert variants == {"ACGDCGE", "ACGDGCE", "AGCDCGE", "AGCDGCE"}


def test_adjacent_modified_tokens_restore_non_cam_residue() -> None:
    variants = generate_modified_mass_equivalent_variants("PEP[Carbamidomethyl@C][Oxidation@M]IDE")

    assert variants == {"PEPCGMIDE", "PEPGCMIDE"}


def test_malformed_modified_token_fails_loudly() -> None:
    with pytest.raises(ValueError, match="missing '@'"):
        generate_modified_mass_equivalent_variants("PEP[Oxidation]IDE")


def test_variant_index_maps_every_search_string_back_to_its_peptide() -> None:
    index = build_variant_index(["PEPTNK", "ACDEK"])

    assert index["PEPTNK"] == {"PEPTNK"}
    assert index["PEPTGGK"] == {"PEPTNK"}
    assert index["ACDEK"] == {"ACDEK"}
    assert all(peptide in index[peptide] for peptide in ("PEPTNK", "ACDEK"))


def test_variant_index_shares_a_key_between_peptides_that_explain_it() -> None:
    index = build_variant_index(["PEPTNK", "PEPTGGK"])

    assert index["PEPTGGK"] == {"PEPTNK", "PEPTGGK"}


def test_grouping_is_transitive_across_chained_substitutions() -> None:
    classes = group_mass_equivalent(["GGGGG", "NGGG", "NNG"])

    assert len(set(classes.values())) == 1
    assert set(classes) == {"GGGGG", "NGGG", "NNG"}


def test_grouping_keeps_unrelated_peptides_apart() -> None:
    classes = group_mass_equivalent(["ACDEK", "FGHIK"])

    assert classes["ACDEK"] == "ACDEK"
    assert classes["FGHIK"] == "FGHIK"


def test_analysis_convention_loses_no_substitution() -> None:
    """Both I/L spellings are enumerated, so an I->L caller keeps the full relation."""
    swap_table = build_swap_table()
    canonical = {(normalize_peptide_sequence(orig), normalize_peptide_sequence(repl)) for orig, repl in swap_table}

    assert canonical <= set(swap_table)
    assert all(orig != repl for orig, repl in canonical)


def test_normalizer_choice_reaches_the_callers_alphabet() -> None:
    index = build_variant_index(["PEPTLGK"], normalize=normalize_peptide_sequence)

    assert all("I" not in key for key in index)
    assert any(key != "PEPTLGK" for key in index)
