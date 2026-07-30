import pytest

from alphanovo.utils.mass_equivalent import (
    generate_modified_mass_equivalent_variants,
    parse_modified_peptide,
)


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


def test_parse_modified_peptide_reconstructs_residues_and_protections() -> None:
    sequence, protected_residues = parse_modified_peptide(
        "[Acetyl@Any_N-term]A[Carbamidomethyl@C][Oxidation@M][Phospho@S][Amidated@Any_C-term]"
    )

    assert sequence == "ACMS"
    assert protected_residues == frozenset({"C", "M", "S"})


def test_terminal_token_does_not_protect_an_unrelated_residue() -> None:
    sequence, protected_residues = parse_modified_peptide("[Gln->pyro-Glu@Q^Any_N-term]AEISASAPSTLR")

    assert sequence == "AEISASAPSTLR"
    assert protected_residues == frozenset()


@pytest.mark.parametrize(
    "modified",
    [
        "PEP[Oxidation@M",
        "PEP]TIDE",
        "PEP[Oxidation@X]IDE",
        "PEP[Oxidation@@M]IDE",
        "PEP[@M]IDE",
    ],
)
def test_parse_modified_peptide_rejects_malformed_tokens(modified: str) -> None:
    with pytest.raises(ValueError):
        parse_modified_peptide(modified)
