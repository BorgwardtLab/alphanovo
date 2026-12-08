import pandas as pd
import pytest

from experiments.inference_speed.speed_recall_frontier import SPECIES, fastest_points, pareto_frontier


def test_frontier_keeps_ties_and_drops_points_matched_on_one_axis():
    points = pd.DataFrame(
        {
            "configuration": ["tie_a", "tie_b", "same_speed_lower_recall", "faster"],
            "throughput_median": [100.0, 100.0, 100.0, 200.0],
            "recall": [0.6, 0.6, 0.5, 0.4],
        }
    )
    assert pareto_frontier(points).configuration.tolist() == ["tie_a", "tie_b", "faster"]


def _plot_rows(configurations: list[tuple[str, float | None, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"species": species, "model": model, "K": k, "configuration": configuration, "gpu": gpu}
            | {"throughput_median": 10.0, "recall": 0.5}
            for species in SPECIES
            for model, k, configuration, gpu in configurations
        ]
    )


def test_fastest_points_keep_one_alphanovo_configuration_per_beam_width():
    rows = _plot_rows(
        [
            ("AlphaNovo", 1, "AlphaNovo_K1_B2048_hdf", "H100 PCIe"),
            ("AlphaNovo", 10, "AlphaNovo_K10_B512_hdf", "H100 PCIe"),
            ("Casanovo", None, "Casanovo_B2048", "H100 PCIe"),
        ]
    )
    assert len(fastest_points(rows)) == 3 * len(SPECIES)


def test_fastest_points_reject_mixed_gpu_types():
    rows = _plot_rows(
        [("AlphaNovo", 10, "AlphaNovo_K10_B256_hdf", "H100 SXM"), ("Casanovo", None, "Casanovo_B512", "H100 PCIe")]
    )
    with pytest.raises(ValueError, match="one GPU type"):
        fastest_points(rows)


@pytest.mark.parametrize(
    ("model", "k", "configuration"), [("AlphaNovo", 10, "AlphaNovo_K10_B256_hdf"), ("Casanovo", None, "Casanovo_B512")]
)
def test_fastest_points_reject_a_setting_timed_at_two_batches(model, k, configuration):
    rows = _plot_rows([(model, k, configuration, "H100 PCIe")])
    rows.loc[rows.species == "n_crassa", "configuration"] = f"{configuration}_other_batch"
    with pytest.raises(ValueError, match="one timed configuration"):
        fastest_points(rows)
