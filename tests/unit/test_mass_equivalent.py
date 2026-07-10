import pytest

from alphanovo.utils.mass_equivalent import (
    _MOD_COMPOSITION,
    _canonical,
    _parse_composition,
    _run_composition,
    build_mod_equivalences,
    generate_modified_mass_equivalent_variants,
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


def test_mod_equivalences_include_deamidation_and_consumed_rearrangements() -> None:
    pairs = {(e.modification, e.unmodified_residues) for e in build_mod_equivalences()}
    assert ("Deamidated@N", "D") in pairs
    assert ("Deamidated@Q", "E") in pairs
    assert ("Acetyl@K", "GI") in pairs
    assert ("Carbamidomethyl@C", "CG") in pairs


def test_mod_equivalences_are_composition_exact() -> None:
    # Every emitted pair must be an exact elemental-composition match, never a near-isobar.
    for equivalence in build_mod_equivalences():
        modified = _run_composition(equivalence.modified_residue) + _parse_composition(
            _MOD_COMPOSITION[equivalence.modification]
        )
        assert _canonical(modified) == _canonical(_run_composition(equivalence.unmodified_residues))
        assert equivalence.unmodified_residues != equivalence.modified_residue


def test_mod_equivalences_only_cover_residue_anchored_modifications() -> None:
    # Terminal modifications (Any_N-term, Any_C-term, pyro-Glu) do not substitute for a
    # residue and must be excluded.
    for equivalence in build_mod_equivalences():
        location = equivalence.modification.split("@", 1)[1]
        assert location in "GAVLIPFWMSTCYHDENQKR"
