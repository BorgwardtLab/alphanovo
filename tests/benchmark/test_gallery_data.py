from pathlib import Path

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


def test_load_bootstrap_evidence_combines_summaries(tmp_path):
    prefixes = [tmp_path / species / "bootstrap" for species in ("one", "two")]
    summaries = [_write_bundle(prefix, prefix.parent.name) for prefix in prefixes]

    evidence = load_bootstrap_evidence(prefixes)

    pd.testing.assert_frame_equal(evidence, pd.concat(summaries, ignore_index=True))


def test_load_bootstrap_evidence_rejects_duplicate_keys_across_prefixes(tmp_path):
    prefixes = [tmp_path / name / "bootstrap" for name in ("first", "second")]
    for prefix in prefixes:
        _write_bundle(prefix, "one")

    with pytest.raises(ValueError, match="duplicate bootstrap key"):
        load_bootstrap_evidence(prefixes)
