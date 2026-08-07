import pandas as pd
import pytest

from alphanovo.utils.data import Results
from scripts.inference import _score_population_complete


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


def test_failed_prediction_write_keeps_the_prior_csv(tmp_path, monkeypatch):
    """An interrupted write must leave the previous complete CSV, not a truncated one.

    This is the failure SLURM actually produces: a timeout or OOM kill part-way through writing
    predictions. A short CSV would be read downstream as a complete, smaller run.
    """
    original = pd.DataFrame({"spec_idx": [0], "beam_rank": [0]})
    Results(metrics=None, predictions=original, name="sample").save(tmp_path)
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
        ).save(tmp_path)

    assert predictions_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob(".*.tmp"))
