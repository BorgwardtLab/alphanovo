import pytest

from alphanovo.cli.extend_fasta import _find_mass_equivalent_matches
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.mass_equivalent import build_variant_index, unsubstituted_residues


def test_variant_index_maps_search_strings_to_source_peptides() -> None:
    index = build_variant_index(["PEPTNK", "PEPTGGK", "ACDEK"])

    assert index["PEPTNK"] == {"PEPTNK", "PEPTGGK"}
    assert index["PEPTGGK"] == {"PEPTNK", "PEPTGGK"}
    assert index["ACDEK"] == {"ACDEK"}


def test_variant_index_uses_the_canonical_alphabet() -> None:
    index = build_variant_index([normalize_peptide_sequence("PEPTNLK")])

    assert all("L" not in key for key in index)
    assert index["PEPTGGIK"] == {"PEPTNIK"}


def test_modified_layer_explains_carbamidomethyl_cysteine() -> None:
    peptide = "PEPTCK"
    modified = {peptide: {"PEPT[Carbamidomethyl@C]K"}}

    assert "PEPTCGK" not in build_variant_index([peptide])
    assert build_variant_index([peptide], modified=modified)["PEPTCGK"] == {peptide}


def test_variant_index_matches_the_unchanged_fasta_extension_relation() -> None:
    peptides = ["PEPTNK", "PEPTCK", "ACDEK"]
    modified = {"PEPTCK": {"PEPT[Carbamidomethyl@C]K"}}
    reference = {"sp|TEST|TEST": "MKWVTPEPTGGKAAPEPTCGKYYACDEKZZ"}

    canonical = _find_mass_equivalent_matches(set(peptides), reference, peptide_to_modified=modified)
    index = build_variant_index(peptides, modified=modified)
    text = next(iter(reference.values()))
    scanned = {peptide for key, sources in index.items() if key in text for peptide in sources}

    assert canonical <= scanned
    assert {"PEPTNK", "PEPTCK"} <= scanned


def test_pathological_modified_fan_out_fails_before_materialization() -> None:
    peptide = "C" * 13
    modified = {peptide: {"[Carbamidomethyl@C]" * 13}}

    with pytest.raises(ValueError, match=r"8,192 strings, over the 4,096 cap"):
        build_variant_index([peptide], modified=modified)


def test_unsubstituted_residues_replays_the_matching_relation() -> None:
    assert unsubstituted_residues("NNWPQGPTFGNTK", "NNWPQGPTFGGGTK") == 12
    assert unsubstituted_residues("FDEYAFHWVR", "FEDYAFHWVR") == 8
    assert unsubstituted_residues("PEPTIDEK", "PEPTIDEK") == 8
    assert unsubstituted_residues("AAAAAAAAA", "WWWAAAWWW") is None


def test_carbamidomethyl_rewrite_costs_its_cysteine() -> None:
    modified = ["[Carbamidomethyl@C]GAAAAAAA"]

    assert unsubstituted_residues("CGAAAAAAA", "CGGAAAAAAA", modified=modified) == 8
