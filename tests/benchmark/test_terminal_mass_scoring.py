import json

import pytest
import torch

from alphanovo.utils.metrics import MassPrecisionRecallBatched, MassRecallAtFDR, PeptideMassView, mass_peptide_match
from experiments.benchmark.bootstrap_metrics import _cache_arrays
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
    confidence = torch.tensor([0.9])
    metric = MassPrecisionRecallBatched(alphabet)
    assert metric.aa_pep_matching(predictions, targets, None, None) == (residues, residues, residues, 1, 1)
    assert MassRecallAtFDR(alphabet)._get_peptide_matches(targets, predictions) == [True]

    row = psm_rows("terminal", predictions, targets, confidence, alphabet)[0]
    assert row["is_correct"]
    assert row["emitted"]
    assert len(json.loads(row["target_masses"])) == residues
    assert json.loads(row["target_masses"]) == pytest.approx(json.loads(row["pred_masses"]), abs=0.001)
    assert row["mgf_sequences"] == targets[0].tolist()
    assert row["pred_sequences"] == predictions[0].tolist()

    arrays = _cache_arrays(predictions, targets.tolist(), confidence, alphabet)
    assert arrays["pep_match"].tolist() == [1]
    assert arrays["aa_matches"].tolist() == [residues]
    assert arrays["aa_target"].tolist() == [residues]
    assert arrays["aa_predicted"].tolist() == [residues]


@pytest.mark.parametrize("prediction", ["APEPTIDE", "AP[+42.011]EPTIDE"])
def test_terminal_mass_correction_does_not_hide_missing_or_mislocalized_mass(peptide_pair, prediction):
    alphabet, targets, predictions = peptide_pair("[+42.011]-APEPTIDE", prediction)
    assert MassRecallAtFDR(alphabet)._get_peptide_matches(targets, predictions) == [False]
    assert not psm_rows("terminal", predictions, targets, None, alphabet)[0]["is_correct"]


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
    view = PeptideMassView(alphabet)
    masses = view(tokens)
    assert masses
    assert not mass_peptide_match(masses, masses)
    assert view([alphabet.cls_idx, alphabet.eos_idx, alphabet.padding_idx]) == []
