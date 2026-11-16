import pytest

from alphanovo.utils.mass_equivalent import (
    MassEquivalentSearchOptions,
    build_swap_table,
    find_mass_equivalent_matches,
    generate_modified_mass_equivalent_variants,
    generate_variants,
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


def test_deamidated_d_reverts_to_n() -> None:
    variants = generate_variants("VEIIANDQGDR", build_swap_table())

    assert "VEIIANDQGNR" in variants


def test_deamidated_e_reverts_to_q() -> None:
    variants = generate_variants("ASVDANDNSGTDSER", build_swap_table())

    assert "ASVDANDNSGTDSQR" in variants


def test_deamidation_reversion_is_directional() -> None:
    variants = generate_variants("VEIIANDQGNR", build_swap_table())

    assert "VEIIANDQGDR" not in variants


def test_double_deamidation_needs_two_substitutions() -> None:
    table = build_swap_table()

    assert "VEIIANNQGNR" not in generate_variants("VEIIANDQGDR", table)
    assert "VEIIANNQGNR" in generate_variants("VEIIANDQGDR", table, max_substitutions=2)


def test_deeper_search_keeps_the_shallower_variants() -> None:
    table = build_swap_table()
    shallow = generate_variants("VEIIANDQGDR", table)
    deeper = generate_variants("VEIIANDQGDR", table, max_substitutions=2)

    assert shallow.issubset(deeper)
    assert len(deeper) > len(shallow)


def test_composed_substitutions_stay_directional() -> None:
    """Composing rounds must not turn an amidated prediction into an acidic reference."""
    variants = generate_variants("VEIIANNQGNR", build_swap_table(), max_substitutions=2)

    assert "VEIIANDQGDR" not in variants


def test_zero_substitutions_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        generate_variants("PEPTIDEK", build_swap_table(), max_substitutions=0)


def test_fasta_attribution_reuses_mass_equivalent_search() -> None:
    explained = find_mass_equivalent_matches(
        {"VEIIANDQGDR", "PEPTIDEK"},
        {"reference": "XXVEIIANDQGNRXX"},
        options=MassEquivalentSearchOptions(chunk_size=1),
    )

    assert explained == {"VEIIANDQGDR"}


@pytest.mark.parametrize(
    ("max_substitutions", "chunk_size", "workers", "expected"),
    [
        (0, None, 1, {"PEPTIDEK"}),
        (1, None, 1, {"PEPTIDEK", "VEIIANDQGDR"}),
        (1, 1, 2, {"PEPTIDEK", "VEIIANDQGDR"}),
    ],
)
def test_exact_matches_join_the_substitution_matches_of_the_requested_depth(
    max_substitutions: int, chunk_size: int | None, workers: int, expected: set[str]
) -> None:
    explained = find_mass_equivalent_matches(
        {"PEPTIDEK", "VEIIANDQGDR", "WWWWK"},
        {"first": "XXPEPTIDEKXX", "second": "XXVEIIANDQGNRXX"},
        options=MassEquivalentSearchOptions(
            max_substitutions=max_substitutions, include_exact=True, chunk_size=chunk_size
        ),
        workers=workers,
    )

    assert explained == expected
