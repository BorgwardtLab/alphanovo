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


REFERENCE_WITH_AND_WITHOUT_ALANINE = {
    "first": "XXPEPTIDEKXX",
    "second": "XXAPEPTHDEKXX",
    "third": "XXTWWAKVVXX",
    "fourth": "XXPEPMFVRXX",
}


@pytest.mark.parametrize(
    ("peptide", "max_substitutions", "expected"),
    [
        ("GPEPTIDEK", 1, {"GPEPTIDEK"}),
        ("PEPTIDEGK", 1, {"PEPTIDEGK"}),
        ("PEPTIDEKG", 1, {"PEPTIDEKG"}),
        ("APEPTGHDEK", 1, {"APEPTGHDEK"}),
        ("APEPTHGDEK", 1, {"APEPTHGDEK"}),
        ("PEGPTIDEK", 2, set()),
        ("GPEPTIDEK", 0, set()),
        ("QPEPTHDEK", 1, set()),
        ("QPEPTHDEK", 2, {"QPEPTHDEK"}),
        ("TWWKGAVV", 1, set()),
        ("TWWKGAVV", 2, {"TWWKGAVV"}),
        ("G", 1, set()),
        ("PEPMGFVR", 1, {"PEPMGFVR"}),
        ("PEPGMFVR", 1, {"PEPGMFVR"}),
    ],
)
def test_carbamidomethyl_on_an_amine_is_read_as_a_glycine(
    peptide: str, max_substitutions: int, expected: set[str]
) -> None:
    """The glycine takes one substitution and composes with a swap in either order."""
    matches = find_mass_equivalent_matches(
        {peptide},
        REFERENCE_WITH_AND_WITHOUT_ALANINE,
        options=MassEquivalentSearchOptions(max_substitutions=max_substitutions),
    )

    assert matches == expected


def test_added_glycine_stays_unexplained_without_the_carbamidomethyl_rule() -> None:
    matches = find_mass_equivalent_matches(
        {"GPEPTIDEK"},
        REFERENCE_WITH_AND_WITHOUT_ALANINE,
        options=MassEquivalentSearchOptions(max_substitutions=2, carbamidomethyl_amines=False),
    )

    assert matches == set()


def test_negative_substitution_budget_fails_loudly() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        MassEquivalentSearchOptions(max_substitutions=-1)


@pytest.mark.parametrize(("carbamidomethyl_amines", "expected"), [(False, {"PEPCIDE"}), (True, set())])
def test_carbamidomethyl_cysteine_reads_as_cg_only_without_alkylation(carbamidomethyl_amines, expected) -> None:
    """An alkylated reference CG would weigh one carbamidomethyl more than the prediction."""
    matches = find_mass_equivalent_matches(
        {"PEPCIDE"},
        {"prot": "XXPEPCGIDEXX"},
        peptide_to_modified={"PEPCIDE": {"PEP[Carbamidomethyl@C]IDE"}},
        options=MassEquivalentSearchOptions(carbamidomethyl_amines=carbamidomethyl_amines),
    )

    assert matches == expected
