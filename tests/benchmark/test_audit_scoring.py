import numpy as np
import pytest
import torch

from experiments.benchmark.audit_scoring import (
    _mass_rows,
    _native_prediction_mass_rows,
    paired_recall_interval,
    pooled_statistics,
)
from experiments.benchmark.scoring_validation import (
    annotation_masses,
    independent_mass_peptide_match,
    validate_mass_rows,
)
from external_model_evals.peptide import evaluation_alphabet


def test_native_mass_audit_retains_mask_residues_and_stops_at_eos():
    alphabet = evaluation_alphabet([])
    aa = alphabet.tok_to_idx["A"]
    masses = _native_prediction_mass_rows(
        alphabet, [[alphabet.cls_idx, alphabet.mask_idx, alphabet.unk_idx, aa, alphabet.eos_idx, aa]]
    )[0]
    assert len(masses) == 3
    assert np.isnan(masses[:2]).all()
    assert masses[2] == alphabet.idx_to_mass[aa]


def _arrays(matches, emitted):
    return {
        "pep_match": np.array(matches, dtype=np.int8),
        "pred_nonempty": np.array(emitted, dtype=np.int8),
        "aa_matches": np.array(matches, dtype=np.int32) * 2,
        "aa_predicted": np.array(emitted, dtype=np.int32) * 2,
        "aa_target": np.full(len(matches), 2, dtype=np.int32),
    }


def test_pooled_statistics_reduces_counts_not_species_average():
    result = pooled_statistics([_arrays([1], [1]), _arrays([0, 0, 0], [1, 0, 0])])
    assert result["pep_recall"] == 0.25
    assert result["pep_precision"] == 0.5
    assert result["aa_recall"] == 0.25
    assert result["aa_precision"] == 0.5


def test_pooled_statistics_rejects_inconsistent_confidence_availability():
    first = _arrays([1], [1])
    second = {**first, "confidence": np.array([0.8])}
    with pytest.raises(ValueError, match="array fields"):
        pooled_statistics([first, second])


def test_paired_recall_interval_does_not_invent_uncertainty_for_no_changes():
    match = np.array([True, False, True])
    assert paired_recall_interval([(match, match)], seed=5) == (0.0, 0.0)


def test_paired_recall_interval_preserves_pairing_and_species_weight():
    pairs = [(np.zeros(2, dtype=bool), np.ones(2, dtype=bool)), (np.ones(8, dtype=bool), np.ones(8, dtype=bool))]
    assert paired_recall_interval(pairs, seed=5) == (0.5, 0.5)


def test_audit_scores_folded_terminal_masses_against_independent_annotations():
    alphabet = evaluation_alphabet(["Acetyl@Any_N-term", "MassShift:+42.010565@A"])
    reference = torch.tensor([alphabet.encode("AC", "Acetyl@Any_N-term", "0")])
    prediction = torch.tensor([alphabet.encode("AC", "MassShift:+42.010565@A", "1")])
    expected = [annotation_masses("AC", "Acetyl@Any_N-term", "0")]
    observed = _mass_rows(alphabet, reference)
    assert validate_mass_rows(expected, observed) == 1
    assert independent_mass_peptide_match(expected[0], _mass_rows(alphabet, prediction)[0])


def test_audit_native_unknown_is_emitted_unmatchable_mass():
    alphabet = evaluation_alphabet([])
    observed = _mass_rows(alphabet, [[alphabet.tok_to_idx["A"], alphabet.unk_idx]])
    assert len(observed[0]) == 2
    assert np.isnan(observed[0][-1])
    assert not independent_mass_peptide_match(annotation_masses("A", "", ""), observed[0])
