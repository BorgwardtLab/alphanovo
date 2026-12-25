import pytest
from alphabase.constants.modification import MOD_MASS

from alphanovo.utils.mass_equivalent import (
    AA_MASS,
    PYROGLUTAMATE,
    MassEquivalentSearchOptions,
    anchor_bag_reference_forms,
    build_swap_table,
    find_mass_equivalent_matches,
    generate_modified_mass_equivalent_variants,
    generate_variants,
    reference_forms,
)

PYRO_Q = PYROGLUTAMATE["Q"]
PYRO_E = PYROGLUTAMATE["E"]
CAM_N_TERM = "Carbamidomethyl@Any_N-term"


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
        ("PEPMGFVR", 2, set()),
        ("PEPGMFVR", 2, set()),
    ],
)
def test_carbamidomethyl_on_an_amine_is_read_as_a_glycine(
    peptide: str, max_substitutions: int, expected: set[str]
) -> None:
    """The glycine takes one substitution and composes with a swap in either order.

    A glycine beside a methionine matches the reference at the rate of chance in plasma, so it is
    not read as carbamidomethyl.
    """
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


@pytest.mark.parametrize(
    ("peptide", "modified", "reference", "max_substitutions", "matched"),
    [
        ("QFTPPVQAAYQK", "[Gln->pyro-Glu@Q^Any_N-term]FTPPVQAAYQK", "XYZKEFTPPVQAAYQKXYZ", 0, True),
        ("EFTPPVQAAYQK", "[Glu->pyro-Glu@E^Any_N-term]FTPPVQAAYQK", "XYZKQFTPPVQAAYQKXYZ", 0, True),
        ("QFTPPVQAAYQK", "QFTPPVQAAYQK", "XYZKEFTPPVQAAYQKXYZ", 2, False),
        ("QFTPPVNAAYQK", "[Gln->pyro-Glu@Q^Any_N-term]FTPPVNAAYQK", "XYZKEFTPPVDAAYQKXYZ", 1, False),
        ("QFTPPVDAAYQK", "[Gln->pyro-Glu@Q^Any_N-term]FTPPVDAAYQK", "XYZKEFTPPVNAAYQKXYZ", 1, True),
        ("QGSGEGDFIAEGGGVR", "[Gln->pyro-Glu@Q^Any_N-term]GSGEGDFIAEGGGVR", "XYZKADSGEGDFIAEGGGVRXYZ", 2, True),
    ],
)
def test_pyroglutamate_reads_as_either_residue_at_no_substitution(
    peptide: str,
    modified: str,
    reference: str,
    max_substitutions: int,
    matched: bool,  # noqa: FBT001
) -> None:
    """Pyroglutamate from Q is the molecule E forms, and the other spelling expands like the peptide.

    The search also substitutes the first residue. ``reference_forms`` keeps it in place and rejects that match.
    """
    matches = find_mass_equivalent_matches(
        {peptide},
        {"prot": reference},
        peptide_to_modified={peptide: {modified}},
        options=MassEquivalentSearchOptions(max_substitutions=max_substitutions),
    )

    assert matches == ({peptide} if matched else set())


def _mass(sequence: str, form: tuple[tuple[int, str], ...]) -> float:
    return sum(AA_MASS[residue] for residue in sequence) + sum(MOD_MASS[name] for _, name in form)


@pytest.mark.parametrize(
    ("peptide", "form", "reference", "options", "expected"),
    [
        ("IWHHTYYNELR", (), "IWHHTFYNELR", {}, {((6, "Oxidation@F"),)}),
        ("IWHHTFYNELR", (), "IWHHTYYNELR", {}, set()),
        ("QFTPPVQAAYQK", ((1, PYRO_Q),), "EFTPPVQAAYQK", {}, {((1, PYRO_E),)}),
        ("EFTPPVQAAYQK", ((1, PYRO_E),), "QFTPPVQAAYQK", {}, {((1, PYRO_Q),)}),
        ("QFTPPVQAAYQK", ((1, PYRO_Q),), "QFTPPVQAAYQK", {}, {((1, PYRO_Q),)}),
        ("QFTPPVQAAYQK", (), "EFTPPVQAAYQK", {"max_substitutions": 2}, set()),
        ("PEPTLDEK", (), "PEPTIDEK", {}, {()}),
        ("VEIIANDQGDR", (), "VEIIANDQGNR", {}, {((10, "Deamidated@N"),)}),
        ("ASVDANDNSGTDSER", (), "ASVDANDNSGTDSQR", {}, {((14, "Deamidated@Q"),)}),
        ("VEIIANDQGDR", (), "VEIIANNQGNR", {}, set()),
        ("WWPEGKTHDER", (), "WWPEKTHDER", {}, {((5, "Carbamidomethyl@K"),)}),
        ("WWPEKTHGDER", (), "WWPEKTHDER", {}, {((7, "Carbamidomethyl@H"),)}),
        ("GMPEPTK", ((2, "Oxidation@M"),), "MPEPTK", {}, {((0, CAM_N_TERM), (1, "Oxidation@M"))}),
        ("GMPEPTK", (), "MPEPTK", {"carbamidomethyl_amines": False}, set()),
        ("GPEPTIDEK", ((0, "Acetyl@Any_N-term"),), "PEPTIDEK", {}, set()),
        ("PEPWIDEK", ((4, "Oxidation@W"),), "PEPADIDEK", {}, set()),
        ("PEPWIDEK", (), "PEPADIDEK", {}, {()}),
        ("WQHYFMPTIDEK", ((6, "Oxidation@M"),), "WQMFYHPTIDEK", {}, set()),
        ("PEPCIDE", ((4, "Carbamidomethyl@C"),), "PEPCGIDE", {"carbamidomethyl_amines": False}, {()}),
        ("PEPCIDE", ((4, "Carbamidomethyl@C"),), "PEPCGIDE", {}, set()),
        ("IIIFDVSR", (), "IIFDIVSR", {"max_substitutions": 2}, {()}),
        ("DGMHWVR", (), "DMHWVR", {}, set()),
        (
            "DGMHWVR",
            (),
            "DMHWVR",
            {"max_substitutions": 2},
            {((0, CAM_N_TERM),), ((3, "Carbamidomethyl@H"),)},
        ),
        ("DAQYAPGYDKR", (), "DAQYAPGYDKV", {"max_substitutions": 2}, {((10, "Carbamidomethyl@K"),)}),
        ("YIFHNFEMR", ((8, "Oxidation@M"),), "YIFHNFMER", {}, {((7, "Oxidation@M"),)}),
        ("QGSGEGDFIAEGGGVR", ((1, PYRO_Q),), "ADSGEGDFIAEGGGVR", {"max_substitutions": 2}, set()),
        ("QVHGIIYDEEK", ((1, PYRO_Q),), "INHGIIYDEEK", {"max_substitutions": 2}, set()),
    ],
)
def test_reference_form_weighs_what_the_predicted_form_weighs(
    peptide: str,
    form: tuple[tuple[int, str], ...],
    reference: str,
    options: dict,
    expected: set[tuple[tuple[int, str], ...]],
) -> None:
    """Each reading moves mass between residues and modifications without changing the total."""
    forms = reference_forms(
        peptide,
        form,
        reference,
        build_swap_table(),
        MassEquivalentSearchOptions(**({"max_substitutions": 1} | options)),
    )

    assert forms == expected
    for placed in forms:
        assert _mass(reference, placed) == pytest.approx(_mass(peptide, form), abs=0.02)


@pytest.mark.parametrize(
    ("peptide", "form", "reference", "expected"),
    [
        ("PEPTMDEK", ((5, "Oxidation@M"),), "PEPTDEMK", {((7, "Oxidation@M"),)}),
        ("AMSMK", ((4, "Oxidation@M"),), "AMMSK", {((3, "Oxidation@M"),)}),
        (
            "PEPTMDEK",
            ((0, "Acetyl@Any_N-term"), (5, "Oxidation@M")),
            "PEPTDEMK",
            {((0, "Acetyl@Any_N-term"), (7, "Oxidation@M"))},
        ),
        ("QAEK", ((1, PYRO_Q),), "QEAK", {((1, PYRO_Q),)}),
        ("QAEK", ((1, PYRO_Q),), "AQEK", set()),
        ("PEPTMDEK", (), "PEPTMDEKK", set()),
    ],
)
def test_anchor_bag_reference_form_moves_each_modification_with_its_residue(
    peptide: str,
    form: tuple[tuple[int, str], ...],
    reference: str,
    expected: set[tuple[tuple[int, str], ...]],
) -> None:
    """The k-th occurrence of a residue keeps its modification, and pyroglutamate stays on the first residue."""
    forms = anchor_bag_reference_forms(peptide, form, reference)

    assert forms == expected
    for placed in forms:
        assert _mass(reference, placed) == pytest.approx(_mass(peptide, form), abs=0.02)
