"""Peptide annotation round trips independent of checkpoint token encodings."""

import csv

import numpy as np
import pytest
import torch
from alphabase.constants.aa import calc_AA_masses
from alphabase.constants.modification import MOD_MASS
from pyprojroot import here
from pyteomics.proforma import MassModification, ProForma, UnimodModification

from alphanovo.peptides import (
    format_sequence_with_mods,
    modification_metadata,
    parse_modified_sequence,
    peptide_annotations,
    reference_residue_masses,
)
from alphanovo.peptides.annotations import Modification
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.utils.metrics import MassAUC, MassPrecisionRecall, MassPrecisionRecallBatched, MassRecallAtFDR


@pytest.mark.parametrize(
    ("sequence", "mods", "sites", "inline", "annotations", "accession"),
    [
        ("VISKTFR", "GG@K", "4", "VISK[GlyGly]TFR", [("GG@K", 4)], 121),
        (
            "HELQANCYEEVKDR",
            "Glutarylation@K;Carbamidomethyl@C",
            "12;7",
            "HELQANC[Carbamidomethyl]YEEVK[Glutarylation]DR",
            [("Glutarylation@K", 12), ("Carbamidomethyl@C", 7)],
            1848,
        ),
    ],
)
def test_catalogue_names_preserve_chemistry(sequence, mods, sites, inline, annotations, accession):
    assert peptide_annotations(sequence, mods, sites) == annotations
    metadata = modification_metadata(mods.split(";")[0])
    assert (metadata.name, metadata.unimod_id) == (annotations[0][0], accession)
    parsed, names, positions, length = parse_modified_sequence(inline)
    assert (parsed, length) == (sequence, len(sequence))
    assert list(zip(names, positions, strict=True)) == sorted(annotations, key=lambda entry: entry[1])


@pytest.mark.parametrize("sequence", ["AUA", "AOA"])
def test_reference_chemistry_accepts_rare_residues(sequence):
    assert parse_modified_sequence(sequence) == (sequence, [], [], len(sequence))
    assert peptide_annotations(sequence, "", "") == []
    assert format_sequence_with_mods(sequence, "", "") == sequence


@pytest.mark.parametrize(
    ("sequence", "mods", "sites"),
    [("", "", ""), ("PEPXIDE", "", ""), ("MPEPXIDE", "Oxidation@M", "1")],
)
@pytest.mark.parametrize("operation", [peptide_annotations, reference_residue_masses])
def test_reference_chemistry_rejects_unresolved_backbones(sequence, mods, sites, operation):
    with pytest.raises(ValueError, match="Unresolved reference residue sequence"):
        operation(sequence, mods, sites)


# Fixed UniMod monoisotopic deltas, independent of AlphaBase's runtime catalogue.
# Records: https://www.unimod.org/modifications_view.php?editid1=<unimod_id_expected>
@pytest.mark.parametrize(
    ("annotation", "residue", "site", "unimod_id_expected", "mass_shift_expected", "label_expected"),
    [
        ("Pyro-carbamidomethyl@C^Any_N-term", "C", 1, 26, 39.994915, "C[UNIMOD:26]AA"),
        ("Label:13C(6)15N(2)+Acetyl@K", "K", 2, 836, 50.024764, "AK[UNIMOD:836]A"),
        ("Label:13C(6)15N(2)+Dimethyl@K", "K", 2, 987, 36.045499, "AK[UNIMOD:987]A"),
        ("Label:13C(6)15N(2)+GG@K", "K", 2, 864, 122.057126, "AK[UNIMOD:864]A"),
        ("Label:13C(1)2H(3)+Oxidation@M", "M", 2, 885, 20.017100, "AM[UNIMOD:885]A"),
        ("Oxidation+NEM@C", "C", 2, 1390, 141.042593, "AC[UNIMOD:1390]A"),
        ("Methyl+Deamidated@N", "N", 2, 528, 14.999666, "AN[UNIMOD:528]A"),
        ("Methyl+Deamidated@Q", "Q", 2, 528, 14.999666, "AQ[UNIMOD:528]A"),
        ("Methyl+Acetyl:2H(3)@K", "K", 2, 768, 59.045045, "AK[UNIMOD:768]A"),
        ("Glu->pyro-Glu+Methyl@E^Any_N-term", "E", 1, 1826, -3.994915, "E[UNIMOD:1826]AA"),
    ],
)
def test_combined_catalogue_annotations_roundtrip(
    annotation, residue, site, unimod_id_expected, mass_shift_expected, label_expected
):
    sequence = residue + "AA" if site == 1 else "A" + residue + "A"
    metadata = modification_metadata(annotation)
    assert metadata.kind == "unimod"
    assert metadata.unimod_id == unimod_id_expected
    assert metadata.mass_shift == pytest.approx(mass_shift_expected, rel=0, abs=1e-6)
    assert format_sequence_with_mods(sequence, annotation, str(site)) == label_expected
    assert parse_modified_sequence(label_expected) == (sequence, [annotation], [site], len(sequence))


def test_mus_musculus_overwrite_regression(alphabet):
    with (here() / "tests/test_data/conversion/mus_musculus_stacked.csv").open(newline="") as fixture:
        row = next(csv.DictReader(fixture))
    assert row["source_row"] == "79"
    assert row["sequence"] == "CHEGGQSYK"
    assert row["mod_sites"] == "1;1"
    names = row["mods"].split(";")
    assert names == ["Ammonia-loss@C^Any_N-term", "Carbamidomethyl@C"]
    label = format_sequence_with_mods(row["sequence"], row["mods"], row["mod_sites"])
    assert parse_modified_sequence(label) == (row["sequence"], names, [1, 1], len(row["sequence"]))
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


@pytest.mark.parametrize(("annotation", "unimod"), [("Butyryl@K", 1289), ("Crotonaldehyde@K", 253)])
def test_isobaric_modifications_preserve_distinct_unimod_identities(annotation, unimod):
    assert modification_metadata("Butyryl@K").mass_shift == modification_metadata("Crotonaldehyde@K").mass_shift

    label = format_sequence_with_mods("AKA", annotation, "2")

    assert label == f"AK[UNIMOD:{unimod}]A"
    assert parse_modified_sequence(label) == ("AKA", [annotation], [2], 3)
    parsed = ProForma.parse(label)
    tag = parsed.sequence[1][1][0]
    assert isinstance(tag, UnimodModification)
    assert tag.value == str(unimod)


@pytest.mark.parametrize(
    ("mods", "sites", "expected_tags"),
    [
        ("Oxidation@M", "1", [(1, UnimodModification, "35")]),
        ("MassShift:+15.995@M", "1", [(1, MassModification, 15.995)]),
        (
            "Acetyl@Any_N-term;Oxidation@M;MassShift:-1.125@M;Amidated@Any_C-term",
            "0;1;1;-1",
            [
                (0, UnimodModification, "1"),
                (1, UnimodModification, "35"),
                (1, MassModification, -1.125),
                (-1, UnimodModification, "2"),
            ],
        ),
    ],
)
def test_exported_annotations_parse_as_standard_proforma(mods, sites, expected_tags):
    label = format_sequence_with_mods("MPEPTIDE", mods, sites)

    parsed = ProForma.parse(label)

    assert "".join(residue for residue, _ in parsed.sequence) == "MPEPTIDE"
    tags = [(0, type(tag), tag.value) for tag in parsed.n_term or []]
    tags.extend(
        (site, type(tag), tag.value)
        for site, (_, residue_tags) in enumerate(parsed.sequence, start=1)
        for tag in residue_tags or []
    )
    tags.extend((-1, type(tag), tag.value) for tag in parsed.c_term or [])
    assert tags == expected_tags


@pytest.mark.parametrize(
    ("annotation", "expected_metadata", "site", "expected_label"),
    [
        (
            "Oxidation@M",
            Modification("M", 15.99491461957, "Oxidation@M", unimod_id=35, kind="unimod"),
            "1",
            "M[UNIMOD:35]P",
        ),
        (
            "Pro->(2S,4R)-4-fluoroproline@P",
            Modification("P", 17.9905781305, "Pro->(2S,4R)-4-fluoroproline@P", kind="alphabase"),
            "2",
            "MP[+17.9905781305]",
        ),
        (
            "MassShift:+12.345678901234567@Any_N-term",
            Modification(
                None,
                12.345678901234567,
                "MassShift:+12.345678901234567@Any_N-term",
                0,
                mass_shift_text="+12.345678901234567",
                kind="mass_delta",
            ),
            "0",
            "[+12.345678901234567]-MP",
        ),
    ],
)
def test_metadata_kinds_retain_chemistry_placement_and_numeric_text(
    annotation, expected_metadata, site, expected_label
):
    assert modification_metadata(annotation) == expected_metadata
    assert format_sequence_with_mods("MP", annotation, site) == expected_label


@pytest.mark.parametrize(
    ("label", "name", "site"),
    [("C[UNIMOD:4]PEP", "Carbamidomethyl@C", 1), ("[UNIMOD:5]-CPEP", "Carbamyl@Any_N-term", 0)],
)
def test_observed_unimod_residue_and_terminal_placement(label, name, site):
    sequence, mods, sites, _ = parse_modified_sequence(label)
    assert sequence == "CPEP"
    assert mods == [name]
    assert sites == [site]


@pytest.mark.parametrize("metric_type", [MassPrecisionRecall, MassPrecisionRecallBatched])
def test_chemical_denominators_include_abstentions_and_unresolved_predictions(alphabet, metric_type):
    truth = [[100.0, 110.0]] * 3
    preds = [[100.0, 110.0], [], [float("nan"), 110.0]]
    metric = metric_type(alphabet)
    if metric_type is MassPrecisionRecallBatched:
        metric.update_masses(preds, truth)
        result = metric.compute()
    else:
        result = metric.compute_masses(preds, truth, torch.ones(3))
    assert float(result["aa_prec"]) == pytest.approx(0.5)
    assert float(result["aa_recall"]) == pytest.approx(1 / 3)
    assert float(result["pep_precision"]) == pytest.approx(0.5)
    assert float(result["pep_recall"]) == pytest.approx(1 / 3)


def test_fdr_recall_keeps_abstaining_references_in_denominator(alphabet):
    metric = MassRecallAtFDR(alphabet)
    result = metric.compute_masses([[100.0], [], [float("nan")]], [[100.0]] * 3, torch.tensor([0.9, 0.99, 0.1]))
    assert result["recall"] == pytest.approx(1 / 3)
    assert result["threshold"] == pytest.approx(0.9)
    assert MassAUC(alphabet).compute_masses([[], []], [[100.0], [100.0]], torch.ones(2)) == 0.0


def test_mask_emitted_residue_keeps_its_precision_denominator(alphabet):
    pred = torch.tensor([[alphabet.cls_idx, alphabet.mask_idx, alphabet.eos_idx]])
    masses = alphabet.get_residue_masses(pred)
    assert len(masses) == 1
    assert len(masses[0]) == 1
    assert np.isnan(masses[0][0])
    metric = MassPrecisionRecallBatched(alphabet)
    metric.update_masses(masses, [[100.0]])
    assert metric.n_pred_pep == 1
    assert metric.n_pred_aa == 1
    assert metric.compute()["pep_precision"] == 0


@pytest.mark.parametrize("metric_type", [MassPrecisionRecall, MassPrecisionRecallBatched])
def test_acetylated_token_metrics_count_residues_with_abstention(alphabet, test_data, metric_type):
    sequence = test_data["vhkphk"]["sequence"]
    acetylated = torch.tensor(alphabet.encode(sequence, "Acetyl@Any_N-term", "0"))
    abstention = torch.tensor([], dtype=torch.long)
    pred = alphabet.pad_to_length([acetylated, abstention], 30)
    other = test_data["rpisadsaimnpask"]
    truth = alphabet.pad_to_length([acetylated, other["expected_tokens"]], 30)
    masses = alphabet.get_residue_masses(pred)
    unmodified = alphabet.get_residue_masses(test_data["vhkphk"]["expected_tokens"].unsqueeze(0))[0]
    assert len(masses[0]) == len(sequence)
    assert masses[0][0] == pytest.approx(unmodified[0] + MOD_MASS["Acetyl@Any_N-term"])
    assert masses[0][1:] == unmodified[1:]
    assert masses[1] == []
    metric = metric_type(alphabet)
    if metric_type is MassPrecisionRecallBatched:
        metric.update(pred, truth)
        result = metric.compute()
        assert metric.n_pred_aa == len(sequence)
        assert metric.n_targ_aa == len(sequence) + len(other["sequence"])
        assert metric.n_pred_pep == 1
        assert metric.n_targ_pep == 2
    else:
        result = metric.compute_unbatched(pred, truth, conf=torch.ones(2))
    expected = {
        "aa_prec": 1.0,
        "aa_recall": len(sequence) / (len(sequence) + len(other["sequence"])),
        "pep_precision": 1.0,
        "pep_recall": 0.5,
    }
    assert {key: float(value) for key, value in result.items()} == pytest.approx(expected)


@pytest.mark.parametrize(
    "split", ["Carbamidomethyl@C;Ammonia-loss@C^Any_N-term", "Carboxymethyl@C;Dehydrated@C^Any_N-term"]
)
def test_established_incremental_cyclization_routes_match_combined_product(split):
    sequence = "CHEGGQSYK"
    masses = reference_residue_masses(sequence, split, "1;1")
    combined = reference_residue_masses(sequence, "Pyro-carbamidomethyl@C^Any_N-term", "1")
    np.testing.assert_allclose(masses, combined, rtol=0, atol=1e-12)
    assert masses[0] == pytest.approx(143.00409957912, abs=1e-12)


def test_numeric_mass_deltas_do_not_modify_global_registry():
    names = set(MOD_MASS)
    actual = reference_residue_masses("MPEPTIDE", "MassShift:+1.125@Any_N-term;MassShift:-2.5@M", "0;1")
    expected = np.asarray(calc_AA_masses("MPEPTIDE"), dtype=np.float64).copy()
    expected[0] += 1.125 - 2.5
    np.testing.assert_array_equal(actual, expected)
    assert set(MOD_MASS) == names


@pytest.mark.parametrize(("residue", "mass"), [("U", 150.953635585), ("O", 237.147726925)])
def test_reference_residues_remain_independent_of_model_vocabulary(alphabet, residue, mass):
    sequence = f"A{residue}A"
    assert parse_modified_sequence(sequence) == (sequence, [], [], 3)
    assert peptide_annotations(sequence, "", "") == []
    assert format_sequence_with_mods(sequence, "", "") == sequence
    assert reference_residue_masses(sequence) == pytest.approx([71.037113805, mass, 71.037113805], abs=1e-6)
    assert residue not in alphabet.tok_to_idx
    with pytest.raises(UnsupportedPeptideEncodingError, match="vocabulary"):
        alphabet.encode(sequence, "", "")
