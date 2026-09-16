import numpy as np
import pytest

from experiments.benchmark.audit_scoring import authenticated_arrays, paired_recall_interval, pooled_statistics
from experiments.benchmark.bootstrap_metrics import _sha256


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


def test_baseline_authentication_rejects_reordered_rows_with_identical_aggregate_metrics(tmp_path):
    path = tmp_path / "baseline.npz"
    original = _arrays([1, 0], [1, 1])
    np.savez_compressed(path, **original)
    digest = _sha256(path)
    assert authenticated_arrays(path, digest)["pep_match"].tolist() == [1, 0]
    np.savez_compressed(path, **{key: value[::-1] for key, value in original.items()})
    with pytest.raises(ValueError, match="baseline array digest"):
        authenticated_arrays(path, digest)
