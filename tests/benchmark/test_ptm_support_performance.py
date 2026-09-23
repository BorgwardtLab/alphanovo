from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from experiments.benchmark import ptm_support_performance
from experiments.benchmark.census_ptm_training_support import _census_shard


def test_census_counts_psms_and_exact_unique_sequences(tmp_path: Path) -> None:
    shard = tmp_path / "data-00000.arrow"
    table = pa.table(
        {
            "sequence": ["PEPTIDE", "PEPTIDE", "OTHER"],
            "mods": ["Acetyl@Protein_N-term;Oxidation@M", "Acetyl@Any_N-term", "Acetyl@Any_N-term"],
        }
    )
    with pa.OSFile(str(shard), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)

    counts, sequences, rows = _census_shard(
        (
            shard,
            frozenset({"Acetyl@Any_N-term", "Oxidation@M"}),
            {"Acetyl@Protein_N-term": "Acetyl@Any_N-term"},
        )
    )

    assert rows == 3
    assert counts == {"Acetyl@Any_N-term": 3, "Oxidation@M": 1}
    assert sequences == {"Acetyl@Any_N-term": {"PEPTIDE", "OTHER"}, "Oxidation@M": {"PEPTIDE"}}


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
