import pandas as pd
import pytest

from experiments.inference_speed.speed_recall_frontier import HEADLINE_BATCH, SPECIES, headline_points, pareto_frontier


def test_frontier_keeps_ties_and_drops_points_matched_on_one_axis():
    points = pd.DataFrame(
        {
            "configuration": ["tie_a", "tie_b", "same_speed_lower_recall", "faster"],
            "throughput_median": [100.0, 100.0, 100.0, 200.0],
            "recall": [0.6, 0.6, 0.5, 0.4],
        }
    )
    assert pareto_frontier(points).configuration.tolist() == ["tie_a", "tie_b", "faster"]


def _plot_rows(gpu_by_model: dict[str, str]) -> pd.DataFrame:
    rows = [
        {"species": species, "model": model, "batch": batch, "gpu": gpu, "throughput_median": 10.0, "recall": 0.5}
        for species in SPECIES
        for model, gpu in gpu_by_model.items()
        for batch in (32, HEADLINE_BATCH)
    ]
    return pd.DataFrame(rows)


def test_headline_points_keep_only_the_headline_alphanovo_batch():
    points = headline_points(_plot_rows({"AlphaNovo": "H100", "Casanovo": "H100"}))
    assert set(points[points.model == "AlphaNovo"].batch) == {HEADLINE_BATCH}
    assert set(points[points.model == "Casanovo"].batch) == {32, HEADLINE_BATCH}


def test_headline_points_reject_mixed_gpu_types():
    with pytest.raises(ValueError, match="one GPU type"):
        headline_points(_plot_rows({"AlphaNovo": "H100 SXM", "Casanovo": "H100 PCIe"}))


def test_headline_points_reject_data_without_the_headline_batch():
    rows = _plot_rows({"AlphaNovo": "H100", "Casanovo": "H100"})
    with pytest.raises(ValueError, match="headline batch"):
        headline_points(rows[(rows.model != "AlphaNovo") | (rows.batch != HEADLINE_BATCH)])
