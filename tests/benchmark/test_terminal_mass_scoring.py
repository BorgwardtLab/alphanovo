import json
import math

import pytest
import torch

from alphanovo.utils.metrics import (
    MassPrecisionRecall,
    MassPrecisionRecallBatched,
    mass_peptide_match,
)
from experiments.benchmark.bootstrap_metrics import _cache_arrays
from experiments.benchmark.scoring_validation import annotation_masses, independent_mass_peptide_match
from external_model_evals.external_model_helpers import psm_rows
from external_model_evals.peptide import evaluation_alphabet, parse_prediction


@pytest.fixture
def peptide_pair():
    def encode(target, prediction):
        parsed = [parse_prediction(value) for value in (target, prediction)]
        alphabet = evaluation_alphabet([";".join(mods) for _, mods, _ in parsed])
        tensors = [
            torch.tensor([alphabet.encode(sequence, ";".join(mods), ";".join(map(str, sites)))])
            for sequence, mods, sites in parsed
        ]
        return alphabet, *tensors

    return encode


@pytest.mark.parametrize(
    ("target", "prediction", "residues"),
    [
        ("[+42.010565]-APEPTIDE", "A[+42.011]PEPTIDE", 8),
        ("APEPTIDE-[+12.345]", "APEPTIDE[+12.345]", 8),
        ("[-12.345]-APEPTIDE", "A[-12.345]PEPTIDE", 8),
        ("[+42.011]-A[+12.345]-[-10]", "A[+44.356]", 1),
        ("[+42.011]-SHQTGIQASEDVK", "EHQTGLQASEDVK", 13),
    ],
)
def test_terminal_mass_equivalence_is_shared_by_metrics_exports_and_bootstrap(
    peptide_pair, target, prediction, residues
):
    alphabet, targets, predictions = peptide_pair(target, prediction)
    backbone_ids = (parse_prediction(target)[0].replace("I", "L"),)
    confidence = torch.tensor([0.9])
    metric = MassPrecisionRecallBatched(alphabet)
    assert metric.aa_pep_matching(predictions, targets, None, None) == (residues, residues, residues, 1, 1)
    assert mass_peptide_match(
        alphabet.get_residue_masses(targets[0].tolist()),
        alphabet.get_residue_masses(predictions[0].tolist()),
    )

    row = psm_rows("terminal", predictions, targets, confidence, alphabet, backbone_ids)[0]
    assert row["is_correct"]
    assert row["emitted"]
    assert len(json.loads(row["target_masses"])) == residues
    assert json.loads(row["target_masses"]) == pytest.approx(json.loads(row["pred_masses"]), abs=0.001)
    assert row["mgf_sequences"] == targets[0].tolist()
    assert row["pred_sequences"] == predictions[0].tolist()

    arrays = _cache_arrays(predictions, targets.tolist(), confidence, alphabet, backbone_ids)
    assert arrays["pep_match"].tolist() == [1]
    assert arrays["aa_matches"].tolist() == [residues]
    assert arrays["aa_target"].tolist() == [residues]
    assert arrays["aa_predicted"].tolist() == [residues]


@pytest.mark.parametrize("prediction", ["APEPTIDE", "AP[+42.011]EPTIDE"])
def test_terminal_mass_correction_does_not_hide_missing_or_mislocalized_mass(peptide_pair, prediction):
    alphabet, targets, predictions = peptide_pair("[+42.011]-APEPTIDE", prediction)
    assert not mass_peptide_match(
        alphabet.get_residue_masses(targets[0].tolist()),
        alphabet.get_residue_masses(predictions[0].tolist()),
    )
    assert not psm_rows("terminal", predictions, targets, None, alphabet, ("APEPTLDE",))[0]["is_correct"]


@pytest.mark.parametrize("placement", ["internal", "wrong_end", "without_residue", "unresolved"])
def test_invalid_terminal_tokens_remain_emitted_nonmatches(placement):
    alphabet = evaluation_alphabet(["Acetyl@Any_N-term", "Unresolved@Any_N-term"])
    aa = alphabet.tok_to_idx["A"]
    terminal = alphabet.encode("", "Acetyl@Any_N-term", "0")[0]
    unresolved = alphabet.encode("", "Unresolved@Any_N-term", "0")[0]
    tokens = {
        "internal": [aa, terminal, aa],
        "wrong_end": [aa, terminal],
        "without_residue": [terminal],
        "unresolved": [unresolved],
    }[placement]
    masses = alphabet.get_residue_masses(tokens)
    assert masses
    assert not mass_peptide_match(masses, masses)
    assert alphabet.get_residue_masses([alphabet.cls_idx, alphabet.eos_idx, alphabet.padding_idx]) == []


@pytest.mark.parametrize("container", ["sequence", "batch", "sequence_list", "batch_list"])
def test_nonbatched_precision_recall_never_truncates_full_peptide_correctness(peptide_pair, container):
    alphabet, targets, predictions = peptide_pair("A" * 100 + "D", "A" * 100 + "G")
    confidence = torch.tensor([0.9])
    if container == "sequence":
        targets, predictions = targets[0], predictions[0]
    elif container == "sequence_list":
        targets, predictions = [targets[0]], [predictions[0]]
    elif container == "batch_list":
        targets, predictions = [targets], [predictions]
    metric = MassPrecisionRecall(alphabet)
    result = metric.compute_unbatched(predictions, targets, None, None, confidence)
    assert result["pep_recall"] == 0.0
    # A second full call after reset must not retain truncated/cached correctness.
    metric.reset()
    assert metric.compute_unbatched(targets, targets, None, None, confidence)["pep_recall"] == 1.0


def test_long_peptide_mass_oracle_rejects_last_residue_mismatch():
    assert not independent_mass_peptide_match(
        annotation_masses("A" * 100 + "D", "", ""),
        annotation_masses("A" * 100 + "G", "", ""),
    )


def test_native_unknown_token_stays_emitted_and_cannot_be_erased_into_a_match():
    alphabet = evaluation_alphabet([])
    aa = alphabet.tok_to_idx["A"]
    prediction = torch.tensor([[aa, alphabet.unk_idx]])
    target = torch.tensor([[aa]])
    assert math.isnan(alphabet.get_residue_masses([alphabet.unk_idx])[0])
    counts = MassPrecisionRecallBatched(alphabet).aa_pep_matching(prediction, target, None, None)
    assert counts[3:] == (1, 0)
    assert not mass_peptide_match(
        alphabet.get_residue_masses([aa]), alphabet.get_residue_masses([aa, alphabet.unk_idx])
    )


def test_residue_specific_terminal_token_cannot_match_at_an_internal_site():
    alphabet = evaluation_alphabet(["Gln->pyro-Glu@Q^Any_N-term"])
    aa = alphabet.tok_to_idx["A"]
    terminal = alphabet.encode("Q", "Gln->pyro-Glu@Q^Any_N-term", "1")[0]
    assert all(math.isfinite(mass) for mass in alphabet.get_residue_masses([terminal, aa]))
    misplaced = alphabet.get_residue_masses([aa, terminal])
    assert any(math.isnan(mass) for mass in misplaced)
    assert not mass_peptide_match(misplaced, misplaced)


def test_mass_endpoint_preserves_kq_tolerance_without_claiming_chemical_identity(peptide_pair):
    target_masses = annotation_masses("AK", "", "")
    prediction_masses = annotation_masses("AQ", "", "")
    assert target_masses != prediction_masses
    assert independent_mass_peptide_match(target_masses, prediction_masses)
    alphabet, targets, predictions = peptide_pair("AK", "AQ")
    assert mass_peptide_match(
        alphabet.get_residue_masses(targets[0].tolist()),
        alphabet.get_residue_masses(predictions[0].tolist()),
    )
