from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.bootstrap_metrics import bootstrap_group
from experiments.benchmark.gallery_data import load_bootstrap_evidence
from experiments.benchmark.scoring import score_predictions


def _write_bundle(prefix: Path, species: str) -> pd.DataFrame:
    aligned = pd.DataFrame(
        {
            "dataset": "benchmark",
            "species": species,
            "input_file": "prepared.hdf",
            "input_entry_id": ["0", "1"],
            "source_file": "original.raw",
            "source_spectrum_id": ["a", "b"],
            "backbone_id": ["A", "C"],
            "target_masses": [[71.0], [103.0]],
            "pred_masses": [[71.0], [71.0]],
        }
    )
    model = "Alpha__Novo"
    return bootstrap_group({model: score_predictions(aligned, model)}, prefix, num_replicates=8, seed=7)


def test_load_bootstrap_evidence_combines_summaries_and_saved_draws(tmp_path):
    prefixes = [tmp_path / species / "bootstrap" for species in ("one", "two")]
    summaries = [_write_bundle(prefix, prefix.parent.name) for prefix in prefixes]

    evidence = load_bootstrap_evidence(prefixes)

    pd.testing.assert_frame_equal(evidence.direct, pd.concat(summaries, ignore_index=True))
    assert len(evidence.replicates) == len(evidence.direct)
    for prefix, summary in zip(prefixes, summaries, strict=True):
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
            for row in summary.itertuples(index=False):
                key = (row.dataset, row.species, row.model, row.metric)
                np.testing.assert_array_equal(evidence.replicates[key], archive[f"{row.model}__{row.metric}"])


def test_load_bootstrap_evidence_rejects_duplicate_keys_across_prefixes(tmp_path):
    prefixes = [tmp_path / name / "bootstrap" for name in ("first", "second")]
    for prefix in prefixes:
        _write_bundle(prefix, "one")

    with pytest.raises(ValueError, match="duplicate bootstrap key"):
        load_bootstrap_evidence(prefixes)


def test_load_bootstrap_evidence_rejects_inconsistent_saved_summary(tmp_path):
    prefix = tmp_path / "bootstrap"
    summary = _write_bundle(prefix, "one")
    summary.loc[summary.metric.eq("pep_recall"), "point"] = 0
    summary.to_csv(prefix.with_suffix(".csv"), index=False)

    with pytest.raises(ValueError, match="bootstrap summary disagrees"):
        load_bootstrap_evidence([prefix])
