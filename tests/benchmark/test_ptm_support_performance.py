from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark import ptm_support_performance


def test_relationship_frame_joins_checkpoint_training_support(tmp_path: Path, monkeypatch) -> None:
    metrics = pd.DataFrame(
        {
            "panel_key": ["alphanovo", "alphanovo"],
            "short_metric": ["pep_recall", "pep_recall"],
            "stratum": ["acetyl_k", "oxidation_m"],
            "modification": ["Acetyl@K", "Oxidation@M"],
            "value": [0.4, 0.8],
            "psms_emitted": [500, 500],
        }
    )
    monkeypatch.setattr(ptm_support_performance, "load_panel_data", lambda *_: (metrics, pd.DataFrame()))
    support = tmp_path / "training_support.csv"
    pd.DataFrame(
        {
            "stratum": ["acetyl_k", "oxidation_m"],
            "training_psms": [1000, 2000],
            "training_unique_sequences": [100, 200],
        }
    ).to_csv(support, index=False)

    result = ptm_support_performance._relationship_frame(
        "run",
        tmp_path,
        support,
        "alphanovo",
        "pep_recall",
        200,
    )

    assert result.training_psms.tolist() == [1000, 2000]
    assert result.training_unique_sequences.tolist() == [100, 200]


def test_overlapping_strata_association_has_no_independent_sample_p_values() -> None:
    data = pd.DataFrame(
        {
            "training_psms": np.arange(1, 9),
            "training_unique_sequences": np.arange(8, 0, -1),
            "value": np.arange(1, 9),
        }
    )

    result = ptm_support_performance._correlation_tests(data)

    assert result.predictor.tolist() == ["training_psms", "training_unique_sequences"]
    np.testing.assert_allclose(result.spearman_rho, [1.0, -1.0])
    assert result.n_modifications.tolist() == [8, 8]
    assert not any(column.startswith("p_value") for column in result)
    assert result.inference_status.eq("descriptive_only_overlapping_strata").all()
