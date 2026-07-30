import hashlib
import json

import pandas as pd
import pytest

from alphanovo.utils.data import Results, prediction_completion_path
from scripts.inference import _score_population_complete


def _prediction_source(tmp_path, expected_spec_idx_count):
    source = tmp_path / "source.hdf"
    source.write_bytes(b"source spectra")
    stat = source.stat()
    return {
        "expected_spec_idx_count": expected_spec_idx_count,
        "inference_batches_complete": True,
        "source_files": [
            {
                "path": str(source.resolve()),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        ],
    }


@pytest.mark.parametrize(
    ("debug_enabled", "limit_predict_batches", "expected"),
    [
        (False, 1, True),
        (True, None, True),
        (True, 1.0, True),
        (True, 1, False),
        (True, 0.25, False),
    ],
)
def test_score_population_complete_tracks_prediction_batch_limits(
    debug_enabled,
    limit_predict_batches,
    expected,
) -> None:
    assert (
        _score_population_complete(
            debug_enabled=debug_enabled,
            limit_predict_batches=limit_predict_batches,
        )
        is expected
    )


def test_results_save_atomically_publishes_prediction_completion(tmp_path):
    predictions = pd.DataFrame(
        {
            "spec_idx": [0, 0, 1],
            "beam_rank": [0, 1, 0],
            "score_population_complete": [True, True, True],
        }
    )
    results = Results(metrics=None, predictions=predictions, name="sample")

    results.save(tmp_path, prediction_source=_prediction_source(tmp_path, 2))

    predictions_path = tmp_path / "sample_predictions.csv"
    completion = json.loads(prediction_completion_path(predictions_path).read_text())
    assert completion["row_count"] == 3
    assert completion["rank_zero_count"] == 2
    assert completion["spec_idx_count"] == 2
    assert completion["score_population_complete"] is True


def test_failed_prediction_write_keeps_prior_csv_and_removes_completion_claim(tmp_path, monkeypatch):
    original = pd.DataFrame({"spec_idx": [0], "beam_rank": [0]})
    Results(metrics=None, predictions=original, name="sample").save(
        tmp_path,
        prediction_source=_prediction_source(tmp_path, 1),
    )
    predictions_path = tmp_path / "sample_predictions.csv"
    original_bytes = predictions_path.read_bytes()

    def fail_after_partial_write(_self, path, **_kwargs):
        path.write_text("partial")
        raise RuntimeError("simulated interrupted CSV write")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="simulated interrupted CSV write"):
        Results(
            metrics=None,
            predictions=pd.DataFrame({"spec_idx": [1], "beam_rank": [0]}),
            name="sample",
        ).save(tmp_path, prediction_source=_prediction_source(tmp_path, 1))

    assert predictions_path.read_bytes() == original_bytes
    assert not prediction_completion_path(predictions_path).exists()
    assert not list(tmp_path.glob(".*.tmp"))
