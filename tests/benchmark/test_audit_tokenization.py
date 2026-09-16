from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark import audit_tokenization
from experiments.benchmark.audit_tokenization import (
    _compare_arrays,
    _macro_summary,
    _output_path,
    _statistics,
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


def test_confidenceless_predictions_have_no_fdr_estimate(arrays):
    del arrays["confidence"]
    summary = _statistics(arrays)
    assert summary["confidence_available"] is False
    assert "fdr_recall" not in summary["metrics"]
    assert _compare_arrays(arrays, arrays)["recovered_confidence"] == 0


@pytest.fixture
def summary():
    return {
        "dataset": "cell",
        "species": "species",
        "n_spectra": 3,
        "mgf_sha256": "mgf",
        "hdf_sha256": "hdf",
        "target_rows_sha256": "rows",
        "models": {
            "model": {
                "prediction_sha256": "prediction",
                "n_spectra": 3,
                "confidence_available": True,
                "finite_confidence": 2,
            }
        },
        "missing_models": [],
    }


@pytest.mark.parametrize("key", ["target_rows_sha256", "hdf_sha256", "mgf_sha256", "n_spectra"])
def test_pair_validation_rejects_changed_denominator_or_input(summary, key):
    changed = deepcopy(summary)
    changed[key] = "different"
    with pytest.raises(ValueError, match=key):
        _validate_pair(summary, changed)


def test_pair_validation_rejects_different_raw_predictions(summary):
    changed = deepcopy(summary)
    changed["models"]["model"]["prediction_sha256"] = "different"
    with pytest.raises(ValueError, match="prediction_sha256"):
        _validate_pair(summary, changed)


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


def test_outputs_cannot_escape_repository_or_overwrite_existing_file(tmp_path: Path, monkeypatch):
    workspace = tmp_path / "repository"
    monkeypatch.setattr(audit_tokenization, "WORKSPACE", workspace)
    output = workspace / "outputs" / "new"
    assert _output_path(output) == output
    with pytest.raises(ValueError, match="inside this repository"):
        _output_path(tmp_path / "outside")
    path = tmp_path / "existing.json"
    _write_json(path, {"original": True})
    with pytest.raises(FileExistsError):
        _write_json(path, {"original": False})
    assert '"original": true' in path.read_text()
