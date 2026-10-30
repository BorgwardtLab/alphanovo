"""HLA scoring owns chemistry and denominators after private prediction formatting."""

import json

import numpy as np
import pandas as pd
import pytest

from alphanovo.tokenizers import Alphabet
from experiments.immunopeptidomics.hla_2 import make_pxd6939_length_recall as hla2_lengths
from experiments.immunopeptidomics.shared import deleak, denovo_spectra, novor, panel_style


@pytest.fixture
def standardized_hla(tmp_path, prepared_hla_entries):
    alphabet = Alphabet()
    reference_masses = alphabet.get_residue_masses(alphabet.encode("AMPEPTLK", "Oxidation@M", "2"))
    prediction_masses = alphabet.get_residue_masses(alphabet.encode("AMPEPTLK", "", ""))
    references = pd.DataFrame(
        {
            "rawbase": "run",
            "scan": [1, 2, 3, 4],
            "sequence": "AMPEPTLK",
            "peptide_unmod": "AMPEPTLK",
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
            "scan": [1, 2, 3],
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


def test_hla_standardized_masses_preserve_ptms_invalid_emissions_and_missing_predictions(standardized_hla):
    predictions, references, cohort = standardized_hla
    scored = novor.score_predictions(str(predictions), str(references), str(cohort), model="AlphaNovo").set_index(
        "scan"
    )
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
        novor.score_predictions(str(predictions), str(references), str(cohort), model="AlphaNovo")


def test_hla_two_labels_share_acquisition_but_keep_independent_scores_and_heldout_membership(standardized_hla):
    predictions, references, cohort = standardized_hla
    labels = pd.read_parquet(references)
    labels.loc[1, ["scan", "source_spectrum_id"]] = [1, "1"]
    labels.loc[1, ["sequence", "peptide_unmod", "mods", "mod_sites"]] = ["PEPTIDE", "PEPTIDE", "", ""]
    labels.to_parquet(references)
    outputs = pd.read_parquet(predictions)
    alphabet = Alphabet()
    outputs["pred_masses"] = [
        outputs.pred_masses.iloc[1],
        alphabet.get_residue_masses(alphabet.encode("PEPTIDE", "", "")),
        *outputs.pred_masses.iloc[2:].tolist(),
    ]
    outputs.loc[1, ["scan", "source_spectrum_id", "pep_pred"]] = [1, "1", "PEPTLDE"]
    outputs.to_parquet(predictions)

    scored = novor.score_predictions(str(predictions), str(references), str(cohort), model="AlphaNovo")
    assert scored.is_correct.tolist() == [True, True, False, False]
    assert scored.input_entry_id.tolist() == ["1", "2", "3", "4"]
    summary = novor.summarize(scored)
    assert (summary["n_psms"], summary["n_spectra"]) == (4, 3)
    heldout = references.with_name("heldout.parquet")
    labels.iloc[[1]].to_parquet(heldout)
    selected = novor.score_predictions(str(predictions), str(heldout), str(cohort), model="AlphaNovo")
    assert selected.input_entry_id.tolist() == ["2"]
    assert novor.summarize(selected)["peptide_recall"] == 1.0


def test_hla_rejects_predictions_outside_full_prepared_population(standardized_hla):
    predictions, references, cohort = standardized_hla
    outputs = pd.read_parquet(predictions)
    outputs.loc[0, "input_entry_id"] = "unknown"
    outputs.to_parquet(predictions)
    with pytest.raises(ValueError, match="outside the reference cohort"):
        novor.score_predictions(str(predictions), str(references), str(cohort), model="AlphaNovo")


def test_hla_run_without_predictions_retains_all_reference_misses(standardized_hla):
    predictions, references, cohort = standardized_hla
    labels = pd.read_parquet(references)
    missing = labels.iloc[:1].assign(
        rawbase="run_without_outputs", source_file="run_without_outputs.raw", input_file="run_without_outputs.hdf"
    )
    pd.concat([labels, missing], ignore_index=True).to_parquet(references)
    cohort.write_text(json.dumps({"runs": ["run", "run_without_outputs"], "reference": {"path": str(references)}}))
    scored = novor.score_predictions(str(predictions), str(references), str(cohort), model="AlphaNovo")
    assert len(scored) == 5
    assert not scored.loc[scored.rawbase.eq("run_without_outputs"), "emitted"].any()
    summary = novor.summarize(scored)
    assert summary["peptide_recall"] == 0.2
    assert summary["peptide_precision"] == pytest.approx(1 / 3)


@pytest.fixture
def hla_configuration(standardized_hla, tmp_path, monkeypatch):
    predictions, references, cohort = standardized_hla
    entry = {
        "hla_class": "II",
        "gt": str(references),
        "gt_deleaked": str(references),
        "eval_dir": str(tmp_path / "results"),
        "pred_dirs": {"AlphaNovo": str(predictions), "RNoVA": str(predictions)},
        "cohort_path": str(cohort),
        "input_spectra": {"AlphaNovo": str(predictions), "RNoVA": str(predictions)},
        "binding_annotations": str(tmp_path / "binding_annotations.parquet"),
    }
    path = tmp_path / "hla.json"
    path.write_text(json.dumps({"hla_test": entry}))
    monkeypatch.setenv("HLA_CAMPAIGN_CONFIG", str(path))
    return path, entry


def test_hla_configured_canonical_models_all_reach_scoring(hla_configuration, monkeypatch):
    benchmarks = deleak._configured_benchmarks()
    monkeypatch.setattr(panel_style, "BENCHMARKS", benchmarks)
    models = panel_style.models_for_benchmark("hla_test")
    assert models == ["AlphaNovo", "RNoVA"]
    benchmark = benchmarks["hla_test"]
    summaries = {
        model: novor.summarize(
            novor.score_predictions(benchmark.pred_dirs[model], benchmark.gt, benchmark.cohort_path, model=model)
        )
        for model in models
    }
    assert set(summaries) == set(benchmark.pred_dirs)
    assert all(summary["peptide_recall"] == 0.25 for summary in summaries.values())


def test_hla_length_metrics_read_saved_counts_without_rescoring(hla_configuration, monkeypatch):
    _, entry = hla_configuration
    benchmark = deleak._configured_benchmarks()["hla_test"]
    monkeypatch.setattr(novor, "BENCHMARKS", {"hla2_pxd6939": benchmark})
    models = ["AlphaNovo", "RNoVA"]
    with pytest.raises(FileNotFoundError):
        novor.load_scored_frames("hla2_pxd6939", entry["gt"], models)
    novor.save_scores("hla2_pxd6939")
    with pytest.raises(FileExistsError):
        novor.save_scores("hla2_pxd6939")
    counts_before, _, metrics_before = hla2_lengths._load_scored_frames(entry["gt"], models)
    for model in models:
        summary = metrics_before[model].set_index("len_bin").loc["<=12"]
        assert summary["peptide_recall"] == 0.25
        assert summary["peptide_precision"] == pytest.approx(1 / 3)

    predictions_path = entry["pred_dirs"]["AlphaNovo"]
    predictions = pd.read_parquet(predictions_path)
    predictions["pred_masses"] = [predictions.pred_masses.iloc[1], *predictions.pred_masses.iloc[1:].tolist()]
    predictions.to_parquet(predictions_path)

    counts_after, _, metrics_after = hla2_lengths._load_scored_frames(entry["gt"], models)
    pd.testing.assert_series_equal(counts_after, counts_before)
    assert counts_after.sum() == 4
    for model in models:
        summary = metrics_after[model].set_index("len_bin").loc["<=12"]
        assert summary["peptide_recall"] == 0.25
        assert summary["peptide_precision"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("model", ["alphanovo", "RNovA", "UnknownModel"])
def test_hla_configuration_rejects_model_names_instead_of_dropping_them(hla_configuration, model):
    path, entry = hla_configuration
    entry["pred_dirs"][model] = entry["pred_dirs"].pop("RNoVA")
    entry["input_spectra"][model] = entry["input_spectra"].pop("RNoVA")
    path.write_text(json.dumps({"hla_test": entry}))
    with pytest.raises(ValueError, match="canonical model names"):
        deleak._configured_benchmarks()


def test_hla_configuration_requires_membership_for_each_model(hla_configuration):
    path, entry = hla_configuration
    del entry["input_spectra"]["RNoVA"]
    path.write_text(json.dumps({"hla_test": entry}))
    with pytest.raises(ValueError, match="must name the same models"):
        deleak._configured_benchmarks()


def test_saved_hla_counts_preserve_heldout_entry_order(hla_configuration, monkeypatch, tmp_path):
    path, entry = hla_configuration
    heldout = tmp_path / "heldout.parquet"
    labels = pd.read_parquet(entry["gt"]).iloc[[3, 1]]
    labels.to_parquet(heldout, index=False)
    entry["gt_deleaked"] = str(heldout)
    path.write_text(json.dumps({"hla_test": entry}))
    monkeypatch.setattr(novor, "BENCHMARKS", deleak._configured_benchmarks())
    novor.save_scores("hla_test")
    frames = novor.load_scored_frames("hla_test", str(heldout), ["AlphaNovo", "RNoVA"])
    for frame in frames.values():
        assert frame.input_entry_id.tolist() == labels.input_entry_id.tolist()
        assert frame.is_correct.tolist() == [False, True]
        assert frame.aa_target.tolist() == [8, 8]


def test_hla_validates_full_predictions_before_heldout_selection(standardized_hla, tmp_path):
    predictions, references, cohort = standardized_hla
    heldout = tmp_path / "heldout.parquet"
    pd.read_parquet(references).iloc[[1]].to_parquet(heldout, index=False)
    outputs = pd.read_parquet(predictions)
    outputs["pred_masses"] = [[np.inf], *outputs.pred_masses.iloc[1:].tolist()]
    outputs.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="infinity"):
        novor.score_predictions(str(predictions), str(heldout), str(cohort), model="AlphaNovo")
