"""Chemical reference regressions independent of checkpoint token encodings."""

import numpy as np
import pandas as pd
import pytest
from alphabase.constants.aa import calc_AA_masses
from alphabase.constants.modification import MOD_DF, MOD_MASS, calc_modification_mass

from alphanovo.peptides import (
    format_sequence_with_mods,
    modification_metadata,
    parse_modified_sequence,
    reference_residue_masses,
)
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError


@pytest.mark.parametrize(
    ("annotation", "residue", "site", "unimod"),
    [
        ("Pyro-carbamidomethyl@C^Any_N-term", "C", 1, 26),
        ("Label:13C(6)15N(2)+Acetyl@K", "K", 2, 836),
        ("Label:13C(6)15N(2)+Dimethyl@K", "K", 2, 987),
        ("Label:13C(6)15N(2)+GG@K", "K", 2, 864),
        ("Label:13C(1)2H(3)+Oxidation@M", "M", 2, 885),
        ("Oxidation+NEM@C", "C", 2, 1390),
        ("Methyl+Deamidated@N", "N", 2, 528),
        ("Methyl+Deamidated@Q", "Q", 2, 528),
        ("Methyl+Acetyl:2H(3)@K", "K", 2, 768),
        ("Glu->pyro-Glu+Methyl@E^Any_N-term", "E", 1, 1826),
    ],
)
def test_combined_catalogue_annotations_roundtrip(annotation, residue, site, unimod):
    sequence = residue + "AA" if site == 1 else "A" + residue + "A"
    metadata = modification_metadata(annotation)
    assert metadata.unimod_id == unimod
    assert metadata.composition == MOD_DF.loc[annotation, "composition"]
    assert metadata.mass_shift == MOD_DF.loc[annotation, "mass"]
    formatted = format_sequence_with_mods(sequence, annotation, str(site))
    assert parse_modified_sequence(formatted) == (sequence, [annotation], [site], len(sequence))
    expected = calc_AA_masses(sequence) + calc_modification_mass(len(sequence), [annotation], [site])
    np.testing.assert_array_equal(reference_residue_masses(sequence, annotation, str(site)), expected)


@pytest.mark.parametrize(
    "split", ["Carbamidomethyl@C;Ammonia-loss@C^Any_N-term", "Carboxymethyl@C;Dehydrated@C^Any_N-term"]
)
def test_established_incremental_cyclization_routes_match_combined_product(split):
    sequence = "CHEGGQSYK"
    masses = reference_residue_masses(sequence, split, "1;1")
    combined = reference_residue_masses(sequence, "Pyro-carbamidomethyl@C^Any_N-term", "1")
    np.testing.assert_allclose(masses, combined, rtol=0, atol=1e-12)
    assert masses[0] == pytest.approx(143.00409957912, abs=1e-12)


def test_mus_musculus_overwrite_regression(alphabet):
    row = pd.read_csv("tests/test_data/conversion/mus_musculus_stacked.csv").iloc[0]
    assert row["source_row"] == 79
    assert row["sequence"] == "CHEGGQSYK"
    assert row["mod_sites"] == "1;1"
    names = row["mods"].split(";")
    assert names == ["Ammonia-loss@C^Any_N-term", "Carbamidomethyl@C"]
    independent = calc_AA_masses(row["sequence"]) + calc_modification_mass(len(row["sequence"]), names, [1, 1])
    np.testing.assert_array_equal(reference_residue_masses(row["sequence"], row["mods"], row["mod_sites"]), independent)
    assert independent[0] == pytest.approx(143.00409957912, abs=1e-12)
    with pytest.raises(UnsupportedPeptideEncodingError, match="Multiple residue annotations at site 1"):
        alphabet.encode(row["sequence"], row["mods"], row["mod_sites"])


@pytest.mark.parametrize(
    ("sequence", "mods", "sites", "normalized"),
    [
        ("CHEGGQSYK", "Carbamidomethyl@C;Ammonia-loss@C^Any_N-term", "1;1", [1, 1]),
        ("MPEPTIDE", "Acetyl@Any_N-term;Oxidation@M", "0;1", [0, 1]),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term;Deamidated@Q", "0;1", [1, 1]),
        ("AMM", "Met->Hse@M^Any_C-term;Oxidation@M", "-1;3", [3, 3]),
        ("MPEPTIDE", "MassShift:+1.125@M;MassShift:-2.5@M", "1;1", [1, 1]),
    ],
)
def test_multiple_annotations_preserve_names_and_sites(sequence, mods, sites, normalized):
    label = format_sequence_with_mods(sequence, mods, sites)
    assert parse_modified_sequence(label) == (sequence, mods.split(";"), normalized, len(sequence))


def test_numeric_mass_deltas_do_not_modify_global_registry():
    names = set(MOD_MASS)
    actual = reference_residue_masses("MPEPTIDE", "MassShift:+1.125@Any_N-term;MassShift:-2.5@M", "0;1")
    expected = np.asarray(calc_AA_masses("MPEPTIDE"), dtype=np.float64).copy()
    expected[0] += 1.125 - 2.5
    np.testing.assert_array_equal(actual, expected)
    assert set(MOD_MASS) == names


@pytest.mark.parametrize(
    ("label", "name", "site"),
    [("C[UNIMOD:4]PEP", "Carbamidomethyl@C", 1), ("[UNIMOD:5]-CPEP", "Carbamyl@Any_N-term", 0)],
)
def test_observed_unimod_residue_and_terminal_placement(label, name, site):
    sequence, mods, sites, _ = parse_modified_sequence(label)
    assert sequence == "CPEP"
    assert mods == [name]
    assert sites == [site]
