import pytest

from alphanovo.cli.extend_fasta import _find_mass_equivalent_matches
from alphanovo.utils.mass_equivalent import (
    build_variant_index,
    carbamidomethyl_modified_map,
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


def test_a_leucine_spelled_peptide_is_rejected_rather_than_silently_unexpanded() -> None:
    """The swap table is keyed with I/L collapsed onto I, so `GL` would find none of `GI`'s swaps."""
    with pytest.raises(AssertionError, match="not I/L-normalized"):
        build_variant_index(["PEPTGLK"])


def test_variant_keys_stay_in_the_canonical_alphabet() -> None:
    index = build_variant_index([normalize_peptide_sequence("PEPTNLK")])

    assert all("L" not in key for key in index)
    assert index["PEPTGGIK"] == {"PEPTNIK"}


def test_carbamidomethyl_map_keeps_only_the_mass_equivalent_modification() -> None:
    """Carbamidomethyl is the one modification whose nominal mass equals a residue's."""
    pairs = carbamidomethyl_modified_map(
        ["PEPTCK", "PEPTMK"],
        ["PEPT[Carbamidomethyl@C]K", "PEPT[Oxidation@M]K"],
    )

    assert pairs == {"PEPTCK": {"PEPT[Carbamidomethyl@C]K"}}


def test_modified_layer_explains_a_peptide_the_swap_layer_alone_misses() -> None:
    """A reference spelling `CG` explains a carbamidomethylated cysteine; without the layer it does not."""
    peptide = "PEPTCK"
    modified = {peptide: {"PEPT[Carbamidomethyl@C]K"}}

    assert "PEPTCGK" not in build_variant_index([peptide])
    assert build_variant_index([peptide], modified=modified)["PEPTCGK"] == {peptide}


def test_index_relation_matches_the_fasta_extension_that_admitted_the_peptides() -> None:
    """The index is the relation `extend_fasta` used to decide novelty, or a panel disagrees with it.

    `_find_mass_equivalent_matches` is the authority: whatever it calls explained, a scan over this
    index must also call explained, otherwise a peptide the search FASTA never received is counted
    as unexplained evidence downstream.
    """
    peptides = ["PEPTNK", "PEPTCK", "ACDEK"]
    modified = {"PEPTCK": {"PEPT[Carbamidomethyl@C]K"}}
    reference = {"sp|TEST|TEST": "MKWVTPEPTGGKAAPEPTCGKYYACDEKZZ"}

    canonical = _find_mass_equivalent_matches(set(peptides), reference, peptide_to_modified=modified)
    index = build_variant_index(peptides, modified=modified)
    text = next(iter(reference.values()))
    scanned = {peptide for key, sources in index.items() if key in text for peptide in sources}

    assert canonical <= scanned
    assert {"PEPTNK", "PEPTCK"} <= scanned


def test_a_pathological_fan_out_is_named_rather_than_absorbed() -> None:
    """An unbounded index is an OOM kill naming no peptide; the cap makes it a reported error.

    The swap layer substitutes one position at a time, so it grows with length. Only the modified
    layer takes a product over sites, so a peptide carrying many carbamidomethylated cysteines is
    the input that can actually exhaust memory.
    """
    peptide = "C" * 13
    modified = {peptide: {"[Carbamidomethyl@C]" * 13}}

    with pytest.raises(ValueError, match="over the"):
        build_variant_index([peptide], modified=modified)
