import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.benchmark.audit_tokenization import (
    _compare_arrays,
    _macro_summary,
    _output_path,
    _statistics,
    _target_data,
    _target_masses,
    _validate_pair,
    _write_json,
)


@pytest.fixture
def arrays():
    return {
        "pep_match": np.array([1, 0, 0], dtype=np.int8),
        "pred_nonempty": np.array([1, 1, 0], dtype=np.int8),
        "aa_matches": np.array([2, 1, 0]),
        "aa_predicted": np.array([2, 2, 0]),
        "aa_target": np.array([2, 2, 2]),
        "confidence": np.array([0.9, 0.8, np.nan]),
    }


def test_statistics_keep_missing_predictions_in_recall_denominator(arrays):
    result = _statistics(arrays)
    assert result["n_spectra"] == 3
    assert result["emitted"] == 2
    assert result["finite_confidence"] == 2
    assert result["metrics"]["pep_recall"] == pytest.approx(1 / 3)
    assert result["metrics"]["pep_precision"] == 0.5
    assert result["metrics"]["aa_recall"] == 0.5
    assert result["metrics"]["aa_precision"] == 0.75


def test_comparison_counts_both_directions_of_correctness_changes(arrays):
    changed = deepcopy(arrays)
    changed["pep_match"] = np.array([0, 1, 1])
    changed["pred_nonempty"] = np.array([1, 1, 1])
    result = _compare_arrays(arrays, changed)
    assert result["gained_correct"] == 2
    assert result["lost_correct"] == 1
    assert result["changed_emission"] == 1
    changed["confidence"][0] = 0.7
    with pytest.raises(ValueError, match="ranked confidence values changed"):
        _compare_arrays(arrays, changed)


def test_comparison_allows_recovered_confidence_but_rejects_loss(arrays):
    changed = deepcopy(arrays)
    changed["confidence"][2] = 0.3
    assert _compare_arrays(arrays, changed)["recovered_confidence"] == 1
    changed["confidence"][0] = np.nan
    with pytest.raises(ValueError, match="ranked confidence values changed"):
        _compare_arrays(arrays, changed)


def test_confidenceless_predictions_retain_accuracy_metrics(arrays):
    del arrays["confidence"]
    summary = _statistics(arrays)
    assert summary["confidence_available"] is False
    assert set(summary["metrics"]) == {"pep_recall", "pep_precision", "aa_recall", "aa_precision"}
    assert _compare_arrays(arrays, arrays)["recovered_confidence"] == 0


@pytest.fixture
def summary():
    return {
        "dataset": "cell",
        "species": "species",
        "n_spectra": 3,
        "target_data": {"source_rows": [0, 1, 2], "sequence": ["AA", "AC", "AD"]},
        "models": {
            "model": {
                "n_spectra": 3,
                "confidence_available": True,
                "finite_confidence": 2,
            }
        },
        "missing_models": [],
    }


@pytest.mark.parametrize("key", ["target_data", "n_spectra"])
def test_pair_validation_rejects_changed_reference_alignment(summary, key):
    changed = deepcopy(summary)
    changed[key] = "different"
    with pytest.raises(ValueError, match=key):
        _validate_pair(summary, changed)


def test_target_data_retains_order_annotations_and_measured_precursors():
    prepared = SimpleNamespace(
        retained_source_rows=np.array([7, 2]),
        sequence=["AC", "DE"],
        mods=["", "Oxidation@D"],
        mod_sites=["", "1"],
        charge=np.array([2, 3]),
        precursor_mz=np.array([500.2, 600.3]),
    )
    targets = _target_data(prepared)

    assert json.loads(json.dumps(targets)) == {
        "source_rows": [7, 2],
        "sequence": ["AC", "DE"],
        "mods": ["", "Oxidation@D"],
        "mod_sites": ["", "1"],
        "charge": [2, 3],
        "precursor_mz": [500.2, 600.3],
    }


def test_mass_comparison_uses_residue_masses_and_retains_spectrum_boundaries():
    alphabet = SimpleNamespace(token_masses=[71.0371138, 103.009184])

    assert _target_masses(alphabet, [[0, 1], [], [1]]) == [[71.037114, 103.009184], [], [103.009184]]
    assert _target_masses(alphabet, [[0, 1]]) != _target_masses(alphabet, [[1, 0]])


def test_macro_summary_weights_species_equally_and_sums_flip_counts():
    results = [
        {
            "dataset": "cell",
            "species": species,
            "n_spectra": count,
            "comparisons": [
                {
                    "model": "model",
                    "gained_correct": gained,
                    "lost_correct": 0,
                    "recovered_confidence": 0,
                    "before_emitted": count,
                    "after_emitted": count,
                    "metrics": {"pep_recall": {"before": before, "after": after, "delta": after - before}},
                }
            ],
        }
        for species, count, before, after, gained in [("small", 10, 0.2, 0.4, 2), ("large", 90, 0.8, 0.9, 9)]
    ]
    row = _macro_summary(results).iloc[0]
    assert row["before"] == pytest.approx(0.5)
    assert row["after"] == pytest.approx(0.65)
    assert row["delta"] == pytest.approx(0.15)
    assert row["n_spectra"] == 100
    assert row["n_species"] == 2
    assert row["gained_correct"] == 11
    with pytest.raises(ValueError, match="duplicate"):
        _macro_summary([results[0], results[0]])


def test_outputs_use_configured_directory_and_do_not_overwrite_existing_file(tmp_path: Path):
    assert _output_path(tmp_path / "outside") == tmp_path / "outside"
    path = tmp_path / "existing.json"
    _write_json(path, {"original": True})
    with pytest.raises(FileExistsError):
        _write_json(path, {"original": False})
    assert '"original": true' in path.read_text()
