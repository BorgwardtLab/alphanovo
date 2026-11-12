import pytest

from alphanovo.utils.mass_equivalent import (
    MassEquivalentSearchOptions,
    build_same_mass_table,
    build_swap_table,
    collapse_deamidation,
    count_deamidation_reversions,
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


def test_same_mass_table_holds_no_deamidation_reversion() -> None:
    table = build_same_mass_table()

    assert "VEIIANDQGNR" not in generate_variants("VEIIANDQGDR", table)
    assert "VEIIAGGDQGDR" in generate_variants("VEIIANDQGDR", table)


def test_collapse_deamidation_merges_amides_with_acids_and_leucine_with_isoleucine() -> None:
    assert collapse_deamidation("VELIANDQGNR") == collapse_deamidation("VEIIADDEGDR") == "VEIIADDEGDR"


@pytest.mark.parametrize(
    ("written", "reference", "expected"),
    [
        ("VEIIANDQGNR", "VEIIANDQGNR", 0),
        ("VEIIADDEGDR", "VEIIANDQGNR", 3),
        ("VEIIANDQGNR", "VEIIADDQGNR", None),
        ("VEIIANDQGNR", "VEIIANDEGNR", None),
        ("VEIIANDQGNR", "VEIIANDQGNK", None),
    ],
)
def test_reversions_count_only_written_acids_at_reference_amides(
    written: str, reference: str, expected: int | None
) -> None:
    assert count_deamidation_reversions(written, reference) == expected


@pytest.mark.parametrize(
    ("predicted", "max_reversions", "explained"),
    [
        ("GGAGWDIFHYTKV", 3, True),
        ("GGAGWDIFHYTKV", 0, False),
        ("WDIDHETQVKF", 3, True),
        ("WDIDHETEVKF", 3, False),
        ("WNIFHYTEVKA", 3, False),
    ],
    ids=[
        "reversion_beside_two_rewritings",
        "reversion_spends_depth_when_not_free",
        "three_reversions",
        "four_reversions",
        "written_n_at_reference_d",
    ],
)
def test_free_deamidation_reversions_do_not_spend_substitutions(
    predicted: str, max_reversions: int, *, explained: bool
) -> None:
    found = find_mass_equivalent_matches(
        {predicted},
        {"reference": "GRRNQWNLFHYTKVMPSAAWNLNHQTQVKFAAWDLFHYTEVKA"},
        options=MassEquivalentSearchOptions(max_substitutions=2, max_deamidation_reversions=max_reversions),
        workers=2,
    )

    assert found == ({predicted} if explained else set())


def test_fasta_attribution_can_include_exact_matches() -> None:
    explained = find_mass_equivalent_matches(
        {"PEPTIDEK"},
        {"reference": "XXPEPTIDEKXX"},
        options=MassEquivalentSearchOptions(include_exact=True),
    )

    assert explained == {"PEPTIDEK"}
