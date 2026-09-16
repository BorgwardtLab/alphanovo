"""InstaNovo exports retain their chemistry through loading and mass tokenization."""

import json

import pandas as pd
import pytest

from external_model_evals.eval_instanovo_predictions import (
    _load_instanovo_predictions_helper,
    load_instanovo_predictions,
)
from external_model_evals.external_model_helpers import prepare_file_pair, psm_rows


@pytest.fixture
def instanovo_export(tmp_path):
    def write(predictions):
        path = tmp_path / "predictions.csv"
        pd.DataFrame({"predictions": predictions, "score": [0.9] * len(predictions)}).to_csv(path, index=False)
        return path

    return write


@pytest.mark.parametrize(
    ("prediction", "target", "expected_shifts"),
    [
        ("PEPK[UNIMOD:121]TIDE", "PEPKTIDE", {3: 114.042927}),
        ("M[Oxidation]PEPT[+57.023]IDE", "MPEPTIDE", {0: 15.994915, 4: 57.023}),
        ("PEPC[UNIMOD:4]TIDE", "PEPCTIDE", {3: 57.021464}),
    ],
)
def test_instanovo_named_and_numeric_ptms_keep_their_masses(
    tmp_path, instanovo_export, prediction, target, expected_shifts
):
    path = instanovo_export([prediction])
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(f"BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ={target}\nEND IONS\n")

    def loader(value):
        return _load_instanovo_predictions_helper(value, "predictions")

    pair = prepare_file_pair(str(path), str(mgf), loader)
    row = psm_rows("species", pair.predictions, pair.targets, pair.confidence, pair.alphabet)[0]
    assert row["emitted"]
    assert not row["is_correct"]
    assert row["score"] == pytest.approx(0.9)
    pred_masses = json.loads(row["pred_masses"])
    assert len(pred_masses) == len(target)
    for index, target_mass in enumerate(json.loads(row["target_masses"])):
        assert pred_masses[index] == pytest.approx(target_mass + expected_shifts.get(index, 0), abs=1e-4)


def test_instanovo_missing_predictions_load_as_empty_strings(instanovo_export):
    path = instanovo_export(["PEPTIDE", None, ""])
    assert load_instanovo_predictions(str(path), "predictions") == ["PEPTIDE", "", ""]
    loaded = _load_instanovo_predictions_helper(str(path), "predictions")
    assert loaded is not None
    assert loaded.sequences == ["PEPTIDE", "", ""]
    assert loaded.mods == ["", "", ""]
    assert loaded.mod_sites == ["", "", ""]
