"""Prepared benchmark evaluation preserves exact producer masses and labels."""

import json

import numpy as np
import pandas as pd
import pytest

from alphanovo.peptides import reference_residue_masses
from experiments.benchmark.evaluation import ENTRY_KEYS, align_predictions, load_references
from experiments.benchmark.scoring import HEADLINE_METRICS, score_predictions, summarize_scores


@pytest.fixture
def references(tmp_path):
    path = tmp_path / "references.parquet"
    pd.DataFrame(
        {
            "input_file": "prepared.hdf",
            "input_entry_id": ["0007", "0008", "0999"],
            "source_file": "run.raw",
            "source_spectrum_id": ["0007", "0007", "s:999"],
            "sequence": ["PEP", "MPEP", "A" * 150],
            "mods": ["", "MassShift:+0.000000001@M;MassShift:+3.5@M", ""],
            "mod_sites": ["", "1;1", ""],
        }
    ).to_parquet(path)
    return load_references([{"path": str(path), "dataset": "benchmark", "species": "human"}])


@pytest.fixture(params=["csv", "parquet"])
def write_predictions(tmp_path, request):
    def write(frame):
        path = tmp_path / f"predictions.{request.param}"
        frame = frame.copy()
        if request.param == "csv":
            if "pred_masses" in frame:
                frame["pred_masses"] = frame["pred_masses"].map(json.dumps)
            frame.to_csv(path, index=False)
        else:
            frame.to_parquet(path)
        return path

    return write


@pytest.mark.parametrize("masses_explicit", [False, True])
def test_file_scoring_requires_masses_and_preserves_labels_identity_and_denominators(
    references, write_predictions, masses_explicit
):
    assert references.source_spectrum_id.tolist() == ["0007", "0007", "s:999"]
    np.testing.assert_array_equal(
        references.target_masses.iloc[1],
        reference_residue_masses("MPEP", "MassShift:+0.000000001@M;MassShift:+3.5@M", "1;1"),
    )
    predictions = references.iloc[[0]][ENTRY_KEYS].copy()
    predictions["pred_masses" if masses_explicit else "peptide"] = (
        [reference_residue_masses("PEP").tolist()] if masses_explicit else ["PEP"]
    )
    path = write_predictions(predictions)
    if not masses_explicit:
        with pytest.raises(ValueError, match="missing columns:.*pred_masses"):
            align_predictions(path, references)
        return
    aligned = align_predictions(path, references)
    assert aligned.pred_masses.iloc[-1] == []
    metrics = summarize_scores(score_predictions(aligned, "AlphaNovo")).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_recall"]] == pytest.approx(1 / 3)
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 1


def test_exact_producer_masses_and_unresolved_emissions(references, write_predictions):
    masses = [71.037113805 + 1e-9, None]
    predictions = references.iloc[[0]][ENTRY_KEYS].assign(pred_masses=[masses])
    path = write_predictions(predictions)
    aligned = align_predictions(path, references)
    assert aligned.pred_masses.iloc[0][0] == masses[0]
    assert np.isnan(aligned.pred_masses.iloc[0][1])
    assert aligned.pred_masses.iloc[1:].tolist() == [[], []]
