from pathlib import Path

import pandas as pd

from experiments.experiments_n_peaks_coverage_decoder.plot_results import load_results_table


def test_peak_coverage_loader_separates_alphanovo_runs_from_default_baseline(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "species": ["Mus_musculus"],
            "timestamp": ["2026-01-01"],
            "test_loss_epoch": [1.0],
            "test_pep_acc_epoch": [0.7],
        }
    ).to_csv(tmp_path / "encoder_decoder_150_0.8.csv", index=False)
    pd.DataFrame(
        {
            "species": ["Mus-musculus"],
            "test_pep_acc": [0.4],
        }
    ).to_csv(tmp_path / "default_metrics_casanovo_results.csv", index=False)
    default = pd.DataFrame({"species": ["Mus_musculus"], "test_pep_acc": [0.4]})

    result = load_results_table(tmp_path, default_results=default)

    assert set(result["model"]) == {"ours", "default_casanovo"}
    assert set(result["metric"]) == {"test_pep_acc"}
    assert "index" not in result["metric"].tolist()
