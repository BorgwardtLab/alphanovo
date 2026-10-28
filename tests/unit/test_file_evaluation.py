"""File-based evaluation never encodes references in the producing vocabulary."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from pyarrow import ipc

from alphanovo.dataset.collate import Collator
from alphanovo.peptides import reference_residue_masses
from alphanovo.utils.data import write_predictions
from alphanovo.utils.evaluation import align_predictions, evaluate_predictions, load_references
from alphanovo.utils.labeled_spectra import read_labeled_spectra


@pytest.fixture
def reference_files(tmp_path):
    path = tmp_path / "labeled.mgf"
    labels = [("0007", "PEP"), ("0007", "PEP"), ("0007", "M[+1e-9][+3.5]PEP"), ("s:999", "A" * 150)]
    path.write_text(
        "".join(
            f"BEGIN IONS\nSOURCE_FILE=run.raw\nTITLE={identifier}\nSEQ={label}\nEND IONS\n"
            for identifier, label in labels
        )
    )
    return path, [{"path": str(path), "dataset": "benchmark", "species": "human"}]


@pytest.mark.parametrize("format_name", ["csv", "parquet"])
@pytest.mark.parametrize("masses_explicit", [False, True])
def test_file_evaluation_preserves_labels_identity_and_denominators(
    reference_files, tmp_path, format_name, masses_explicit
):
    _, entries = reference_files
    references = load_references(entries)
    assert references.source_spectrum_id.tolist() == ["0007", "0007", "s:999"]
    np.testing.assert_allclose(
        references.target_masses.iloc[1],
        reference_residue_masses("MPEP", "MassShift:+1e-9@M;MassShift:+3.5@M", "1;1"),
        atol=0,
        rtol=0,
    )
    predictions = references.iloc[[0]][["dataset", "species", "source_file", "source_spectrum_id"]].copy()
    predictions["pred_masses" if masses_explicit else "peptide"] = (
        [reference_residue_masses("PEP").tolist()] if masses_explicit else ["PEP"]
    )
    path = tmp_path / f"predictions.{format_name}"
    if format_name == "csv":
        write_predictions(predictions, path)
    else:
        predictions.to_parquet(path)
    aligned = align_predictions(path, references)
    assert aligned.pred_masses.iloc[-1] == []
    metrics = evaluate_predictions(path, references)
    assert metrics["pep_recall"] == pytest.approx(1 / 3)
    assert metrics["pep_precision"] == 0.5


def test_exact_export_masses_and_unresolved_emissions(tmp_path):
    path = tmp_path / "predictions.csv"
    write_predictions(pd.DataFrame({"pred_masses": [[71.037113805 + 1e-9, np.nan], []]}), path)
    values = [json.loads(value) for value in pd.read_csv(path).pred_masses]
    assert values == [[71.037113805 + 1e-9, None], []]


def test_reference_changes_leave_generated_predictions_unchanged(alphabet, greedy_alphanovo_model):
    common = {"mzs": [100.0, 200.0], "intensities": [1.0, 2.0], "model_precursor_mz": 500.0, "charge": 2, "spec_idx": 0}
    labels = [
        {"sequence": "PEP", "mods": "", "mod_sites": ""},
        {"sequence": "M" * 150, "mods": "MassShift:+1e-9@M;MassShift:+3.5@M", "mod_sites": "1;1"},
    ]
    collator = Collator(alphabet, max_length=2, tokenize_targets=False)
    batches = [collator([{**common, **label}]) for label in labels]
    assert batches[0]["gt_tokens"] is None
    assert batches[1]["gt_tokens"] is None
    greedy_alphanovo_model.eval()
    with torch.inference_mode():
        outputs = [greedy_alphanovo_model.predict_step(batch, 0) for batch in batches]
    assert torch.equal(outputs[0].prediction, outputs[1].prediction)
    assert torch.equal(outputs[0].conf, outputs[1].conf)


def test_arrow_references_preserve_complete_labels(reference_files, tmp_path):
    path, entries = reference_files
    original = read_labeled_spectra(path)
    split = tmp_path / "arrow"
    split.mkdir()
    labels = original[["source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"]]
    table = pa.Table.from_pandas(labels, preserve_index=False)
    with (split / "data-00000-of-00001.arrow").open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    references = load_references([{**entries[0], "path": str(split)}])
    assert references.source_spectrum_id.tolist() == ["0007", "0007", "s:999"]
    assert references.target_masses.tolist() == load_references(entries).target_masses.tolist()
