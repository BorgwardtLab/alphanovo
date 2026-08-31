import pytest

from alphanovo.utils.mass_equivalent import generate_modified_mass_equivalent_variants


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


def test_modification_names_carrying_brackets_parse_to_their_residue() -> None:
    """A token ends at its MATCHING bracket, because alphabase names may contain brackets.

    "Pro->...Azabicyclo[3.1.0]hexane...@P" used to be cut at the name's own "]", handing the
    residue parser a fragment with no "@" and crashing every peptide carrying the token.
    """
    modified = "PE[Pro->(1S,3S,5S)-2-Azabicyclo[3.1.0]hexane-2-carboxylic_acid@P]TIDE"

    assert generate_modified_mass_equivalent_variants(modified) == {"PEPTIDE"}
