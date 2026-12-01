"""HLA scoring owns chemistry and denominators after private prediction formatting."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from alphanovo.tokenizers import Alphabet
from experiments.immunopeptidomics.hla_2 import length_recall as hla2_lengths
from experiments.immunopeptidomics.shared import deleak, denovo_spectra, novor, panel_style


@pytest.fixture
def standardized_hla(tmp_path, prepared_hla_entries):
    alphabet = Alphabet()
    reference_masses = alphabet.get_residue_masses([torch.tensor(alphabet.encode("AMPEPTLK", "Oxidation@M", "2"))])[0]
    prediction_masses = alphabet.get_residue_masses([torch.tensor(alphabet.encode("AMPEPTLK", "", ""))])[0]
    references = pd.DataFrame(
        {
            "rawbase": "run",
            "scan": ["1", "2", "3", "4"],
            "sequence": "AMPEPTLK",
            "sample": "sample",
            "mods": "Oxidation@M",
            "mod_sites": "2",
        }
    )
    references = prepared_hla_entries(references)
    references_path = tmp_path / "references.parquet"
    references.to_parquet(references_path)
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({"runs": ["run"], "reference": {"path": str(references_path)}}))
    predictions = pd.DataFrame(
        {
            "rawbase": "run",
            "scan": ["1", "2", "3"],
            "pep_pred": ["AMPEPTLK", "AMPEPTLK", ""],
            "pred_masses": [prediction_masses, reference_masses, [np.nan]],
            "score": [0.9, 0.8, 0.7],
            "emitted": [True, True, True],
            "valid": [True, True, False],
        }
    )
    predictions = prepared_hla_entries(predictions)
    predictions_path = tmp_path / "predictions.parquet"
    predictions.to_parquet(predictions_path)
    return predictions_path, references_path, cohort


def score_full(predictions, references, cohort):
    reference = novor._reference_frame(str(references), str(cohort))
    return novor.score_predictions(str(predictions), reference, model="AlphaNovo")


def test_hla_standardized_masses_preserve_ptms_invalid_emissions_and_missing_predictions(standardized_hla):
    predictions, references, cohort = standardized_hla
    scored = score_full(predictions, references, cohort)
    assert scored.is_correct.tolist() == [False, True, False, False]
    assert scored.emitted.tolist() == [True, True, True, False]
    summary = novor.summarize(scored)
    assert summary["peptide_recall"] == 0.25
    assert summary["peptide_precision"] == pytest.approx(1 / 3)
    assert summary["n_invalid_emitted"] == 1


def test_hla_normalized_loader_rejects_duplicate_entry_identity(standardized_hla):
    predictions, _, _ = standardized_hla
    frame = pd.read_parquet(predictions)
    pd.concat([frame, frame.iloc[:1]], ignore_index=True).to_parquet(predictions)
    with pytest.raises(ValueError, match="repeats a benchmark entry"):
        denovo_spectra.load_top_beam(predictions)


def test_hla_reference_annotations_must_be_resolved(standardized_hla):
    predictions, references, cohort = standardized_hla
    frame = pd.read_parquet(references)
    frame.loc[0, "mods"] = "Unknown@M"
    frame.to_parquet(references)
    with pytest.raises(ValueError, match="Unknown"):
        score_full(predictions, references, cohort)


def test_hla_two_labels_share_acquisition_but_keep_independent_scores_and_heldout_membership(
    standardized_hla, hla_configuration
):
    predictions, references, cohort = standardized_hla
    labels = pd.read_parquet(references)
    labels.loc[1, ["scan", "source_spectrum_id"]] = ["1", "1"]
    labels.loc[1, ["sequence", "mods", "mod_sites"]] = ["PEPTIDE", "", ""]
    labels.to_parquet(references)
    outputs = pd.read_parquet(predictions)
    alphabet = Alphabet()
    outputs["pred_masses"] = [
        outputs.pred_masses.iloc[1],
        alphabet.get_residue_masses([torch.tensor(alphabet.encode("PEPTIDE", "", ""))])[0],
        *outputs.pred_masses.iloc[2:].tolist(),
    ]
    outputs.loc[1, ["scan", "source_spectrum_id", "pep_pred"]] = ["1", "1", "PEPTLDE"]
    outputs.to_parquet(predictions)

    labels.iloc[[1]].to_parquet(hla_configuration[1]["gt_deleaked"])
    novor.save_scores("hla_test")
    scored = novor.load_scored_frames("hla_test", ["AlphaNovo"], deleaked=False)["AlphaNovo"]
    assert scored.is_correct.tolist() == [True, True, False, False]
    assert scored.input_entry_id.tolist() == ["1", "2", "3", "4"]
    summary = novor.summarize(scored)
    assert (summary["n_psms"], summary["n_spectra"]) == (4, 3)
    selected = novor.load_scored_frames("hla_test", ["AlphaNovo"], deleaked=True)["AlphaNovo"]
    assert selected.input_entry_id.tolist() == ["2"]
    assert novor.summarize(selected)["peptide_recall"] == 1.0


def test_hla_rejects_predictions_outside_full_prepared_population(standardized_hla):
    predictions, references, cohort = standardized_hla
    outputs = pd.read_parquet(predictions)
    outputs.loc[0, "input_entry_id"] = "unknown"
    outputs.to_parquet(predictions)
    with pytest.raises(ValueError, match="outside the reference cohort"):
        score_full(predictions, references, cohort)


def test_hla_run_without_predictions_retains_all_reference_misses(standardized_hla):
    predictions, references, cohort = standardized_hla
    labels = pd.read_parquet(references)
    missing = labels.iloc[:1].assign(
        rawbase="run_without_outputs", source_file="run_without_outputs.raw", input_file="run_without_outputs.hdf"
    )
    pd.concat([labels, missing], ignore_index=True).to_parquet(references)
    cohort.write_text(json.dumps({"runs": ["run", "run_without_outputs"], "reference": {"path": str(references)}}))
    scored = score_full(predictions, references, cohort)
    assert len(scored) == 5
    assert not scored.loc[scored.rawbase.eq("run_without_outputs"), "emitted"].any()
    summary = novor.summarize(scored)
    assert summary["peptide_recall"] == 0.2
    assert summary["peptide_precision"] == pytest.approx(1 / 3)


@pytest.fixture
def hla_configuration(standardized_hla, tmp_path, monkeypatch):
    predictions, references, cohort = standardized_hla
    heldout = tmp_path / "heldout.parquet"
    pd.read_parquet(references).iloc[[3, 1]].to_parquet(heldout, index=False)
    entry = {
        "gt": str(references),
        "gt_deleaked": str(heldout),
        "eval_dir": str(tmp_path / "results"),
        "pred_dirs": {"AlphaNovo": str(predictions), "RNoVA": str(predictions)},
        "cohort_path": str(cohort),
        "input_spectra": {"AlphaNovo": str(predictions), "RNoVA": str(predictions)},
        "binding_annotations": str(tmp_path / "binding_annotations.parquet"),
    }
    path = tmp_path / "hla.json"
    path.write_text(json.dumps({"hla_test": entry}))
    monkeypatch.setenv("HLA_CAMPAIGN_CONFIG", str(path))
    monkeypatch.setitem(deleak.BENCHMARKS, "hla_test", deleak._configured_benchmarks()["hla_test"])
    return path, entry


def test_hla_length_metrics_read_saved_counts_for_configured_models(hla_configuration):
    models = panel_style.models_for_benchmark("hla_test")
    assert models == ["AlphaNovo", "RNoVA"]
    with pytest.raises(FileNotFoundError):
        novor.load_scored_frames("hla_test", models, deleaked=False)
    novor.save_scores("hla_test")
    with pytest.raises(FileExistsError):
        novor.save_scores("hla_test")
    counts, _, metrics = novor.load_length_summary("hla_test", models, hla2_lengths.LENGTH_BINS, deleaked=False)
    assert counts.sum() == 4
    for model in models:
        summary = metrics[model].set_index("len_bin").loc["<=12"]
        assert summary["novor_recall"] == 0.25
        assert summary["novor_precision"] == pytest.approx(1 / 3)


def test_hla_configuration_requires_membership_for_each_model(hla_configuration):
    path, entry = hla_configuration
    del entry["input_spectra"]["RNoVA"]
    path.write_text(json.dumps({"hla_test": entry}))
    with pytest.raises(ValueError, match="must name the same models"):
        deleak._configured_benchmarks()


def test_saved_hla_counts_preserve_heldout_entry_order(hla_configuration):
    novor.save_scores("hla_test")
    frames = novor.load_scored_frames("hla_test", ["AlphaNovo", "RNoVA"], deleaked=True)
    for frame in frames.values():
        assert frame.input_entry_id.tolist() == ["4", "2"]
        assert frame.is_correct.tolist() == [False, True]
        assert frame.aa_target.tolist() == [8, 8]


def test_hla_validates_full_predictions_before_heldout_selection(standardized_hla, hla_configuration):
    predictions, _, _ = standardized_hla
    outputs = pd.read_parquet(predictions)
    outputs["pred_masses"] = [[np.inf], *outputs.pred_masses.iloc[1:].tolist()]
    outputs.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="infinity"):
        novor.save_scores("hla_test")
