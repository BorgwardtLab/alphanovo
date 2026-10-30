"""Prepared benchmark evaluation preserves exact producer masses and labels."""

import json

import numpy as np
import pandas as pd
import pytest

from alphanovo.peptides import reference_residue_masses
from experiments.benchmark.evaluation import ENTRY_KEYS, align_predictions, evaluate_predictions, load_references


@pytest.fixture
def reference_files(tmp_path):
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
    return [{"path": str(path), "dataset": "benchmark", "species": "human"}]


@pytest.mark.parametrize("format_name", ["csv", "parquet"])
@pytest.mark.parametrize("masses_explicit", [False, True])
def test_file_evaluation_requires_masses_and_preserves_labels_identity_and_denominators(
    reference_files, tmp_path, format_name, masses_explicit
):
    references = load_references(reference_files)
    assert references.source_spectrum_id.tolist() == ["0007", "0007", "s:999"]
    np.testing.assert_array_equal(
        references.target_masses.iloc[1],
        reference_residue_masses("MPEP", "MassShift:+0.000000001@M;MassShift:+3.5@M", "1;1"),
    )
    predictions = references.iloc[[0]][ENTRY_KEYS].copy()
    predictions["pred_masses" if masses_explicit else "peptide"] = (
        [reference_residue_masses("PEP").tolist()] if masses_explicit else ["PEP"]
    )
    path = tmp_path / f"predictions.{format_name}"
    if format_name == "csv":
        if masses_explicit:
            predictions["pred_masses"] = predictions["pred_masses"].map(json.dumps)
        predictions.to_csv(path, index=False)
    else:
        predictions.to_parquet(path)
    if not masses_explicit:
        with pytest.raises(ValueError, match="missing columns:.*pred_masses"):
            evaluate_predictions(path, references)
        return
    aligned = align_predictions(path, references)
    assert aligned.pred_masses.iloc[-1] == []
    metrics = evaluate_predictions(path, references)
    assert metrics["pep_recall"] == pytest.approx(1 / 3)
    assert metrics["pep_precision"] == 1


@pytest.mark.parametrize("format_name", ["csv", "parquet"])
def test_exact_producer_masses_and_unresolved_emissions(reference_files, tmp_path, format_name):
    references = load_references(reference_files)
    masses = [71.037113805 + 1e-9, None]
    predictions = references.iloc[[0]][ENTRY_KEYS].assign(pred_masses=[masses])
    path = tmp_path / f"predictions.{format_name}"
    if format_name == "csv":
        predictions["pred_masses"] = predictions["pred_masses"].map(json.dumps)
        predictions.to_csv(path, index=False)
    else:
        predictions.to_parquet(path)
    aligned = align_predictions(path, references)
    assert aligned.pred_masses.iloc[0][0] == masses[0]
    assert np.isnan(aligned.pred_masses.iloc[0][1])
    assert aligned.pred_masses.iloc[1:].tolist() == [[], []]
