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


def test_residue_anchored_terminal_token_contributes_its_residue_unprotected() -> None:
    """``Q^Any_N-term`` sits at the Q's own position, so the Q is part of the peptide.

    Measured on the mleb_05396 predictions: of 2,046 rows carrying a residue-anchored terminal
    token, 2,042 reconcile with the unmodified prediction only under this reading and none
    reconcile under the alternative. The residue stays unprotected because the modification
    belongs to the terminus, not to the residue identity.
    """
    sequence, protected_residues = parse_modified_peptide("[Gln->pyro-Glu@Q^Any_N-term]AEISASAPSTLR")

    assert sequence == "QAEISASAPSTLR"
    assert protected_residues == frozenset()


def test_modification_name_may_contain_balanced_brackets() -> None:
    """Unimod names can carry a ring system in brackets, so the first ``]`` is not the delimiter.

    The 135-token alphabet emits this proline modification verbatim; parsing to the first closing
    bracket truncated the token and failed the whole run.
    """
    sequence, protected_residues = parse_modified_peptide(
        "AP[Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P]DE"
    )

    assert sequence == "APPDE"
    assert protected_residues == frozenset({"P"})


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
