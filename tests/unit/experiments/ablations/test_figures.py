"""Ablation figures score each decoder alone and break the axis for outlying rows."""

import csv

import pandas as pd
import pytest

from experiments.ablations.figures.forest import _x_ranges
from experiments.ablations.prediction_inputs import prediction_rows


def test_decoder_rows_select_each_decoders_best_candidate(tmp_path):
    candidates = [("c_to_n", 0.9), ("n_to_c", 0.8), ("c_to_n", 0.7), ("n_to_c", 0.6)]
    with (tmp_path / "species_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["spec_idx", "beam_rank", "uncalibrated_score", "chosen_direction"])
        writer.writeheader()
        writer.writerows(
            {"spec_idx": 1, "beam_rank": rank, "uncalibrated_score": score, "chosen_direction": direction}
            for rank, (direction, score) in enumerate(candidates)
        )
    fused, _ = prediction_rows(tmp_path)
    n_to_c, _ = prediction_rows(tmp_path, decoder="n_to_c")
    assert [row["uncalibrated_score"] for row in (*fused, *n_to_c)] == ["0.9", "0.8"]


@pytest.mark.parametrize(("massive_recall", "segments"), [(0.20, 2), (0.66, 1)])
def test_axis_breaks_only_for_rows_far_below_the_rest(massive_recall, segments):
    recall = [0.69, 0.70, 0.68, massive_recall]
    intervals = pd.DataFrame(
        {"recall": recall, "lower": [r - 0.01 for r in recall], "upper": [r + 0.01 for r in recall]}
    )
    ranges = _x_ranges(intervals)
    assert len(ranges) == segments
    assert all(any(low <= r <= high for low, high in ranges) for r in recall)
