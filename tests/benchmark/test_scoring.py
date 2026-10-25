import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer
import yaml
from typer.testing import CliRunner

from alphanovo.peptides import parse_modified_sequence, reference_residue_masses
from experiments.benchmark.bootstrap_metrics import validate_outputs
from experiments.benchmark.score import HEADLINE_METRICS, run, score_predictions, summarize_scores
from experiments.benchmark.scoring_inputs import align_predictions, load_references


@pytest.fixture
def input_tables(tmp_path: Path) -> tuple[Path, Path]:
    identities = {"dataset": ["benchmark"] * 3, "species": ["species"] * 3, "spectrum_id": ["s:0", "s:1", "s:2"]}
    references = pd.DataFrame(
        {**identities, "backbone_id": ["A", "C", "D"], "target_masses": [[71.0], [103.0], [115.0]]}
    )
    predictions = pd.DataFrame({**identities, "pred_masses": [[71.0], [None], []], "score": [-2.0, 0.8, np.nan]})
    reference_path, prediction_path = tmp_path / "references.parquet", tmp_path / "predictions.parquet"
    references.to_parquet(reference_path, index=False)
    predictions.to_parquet(prediction_path, index=False)
    return reference_path, prediction_path


def test_scores_keep_invalid_emissions_and_negative_confidence(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    scored = score_predictions(align_predictions(predictions, load_references(references)), "AlphaNovo")
    assert scored["emitted"].tolist() == [True, True, False]
    assert scored["is_correct"].tolist() == [True, False, False]
    assert scored["aa_predicted"].tolist() == [1, 1, 0]
    assert scored["aa_matches"].tolist() == [1, 0, 0]
    assert scored["score"].iloc[0] == -2
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 0.5
    assert metrics[HEADLINE_METRICS["aa_precision"]] == 0.5
    assert metrics[HEADLINE_METRICS["pep_recall"]] == pytest.approx(1 / 3)
    assert metrics[HEADLINE_METRICS["aa_recall"]] == pytest.approx(1 / 3)


def test_predictions_align_by_identity_and_cannot_replace_targets(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions).iloc[::-1]
    frame["target_masses"] = [[999.0]] * len(frame)
    frame.to_parquet(predictions, index=False)
    aligned = align_predictions(predictions, load_references(references))
    assert aligned["spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
    assert aligned["target_masses"].tolist() == [[71.0], [103.0], [115.0]]
    assert aligned["pred_masses"].iloc[0] == [71.0]


@pytest.mark.parametrize("confidence", [-np.inf, np.inf])
def test_native_infinite_confidence_remains_an_emitted_error(input_tables: tuple[Path, Path], confidence: float):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["score"] = [-2.0, confidence, np.nan]
    frame.to_parquet(predictions, index=False)
    scored = score_predictions(align_predictions(predictions, load_references(references)), "RNoVA")
    assert scored["emitted"].tolist() == [True, True, False]
    assert scored["score"].iloc[1] == confidence
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 0.5


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate"])
def test_prediction_population_must_match_reference(input_tables: tuple[Path, Path], change: str):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    if change == "missing":
        frame = frame.iloc[:-1]
    elif change == "extra":
        frame = pd.concat([frame, frame.iloc[[0]].assign(spectrum_id="s:extra")], ignore_index=True)
    else:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="population differs|duplicate spectrum"):
        align_predictions(predictions, load_references(references))


def test_incorrect_emission_flag_is_rejected(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["emitted"] = [True, False, False]
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="emission flags"):
        align_predictions(predictions, load_references(references))


@pytest.mark.parametrize("target", [[], [None], [float("inf")], [0.0], [-1.0]])
def test_reference_chemistry_cannot_be_missing(input_tables: tuple[Path, Path], target: list[float]):
    references, _ = input_tables
    frame = pd.read_parquet(references)
    frame["target_masses"] = [target, *frame["target_masses"].iloc[1:].tolist()]
    frame.to_parquet(references, index=False)
    with pytest.raises(ValueError, match="reference masses|infinity"):
        load_references(references)


def test_csv_and_partitioned_parquet_share_the_contract(input_tables: tuple[Path, Path], tmp_path: Path):
    references, predictions = input_tables
    reference_directory = tmp_path / "reference_parts"
    reference_directory.mkdir()
    frame = pd.read_parquet(references)
    frame.iloc[:1].to_parquet(reference_directory / "a.parquet", index=False)
    frame.iloc[1:].to_parquet(reference_directory / "b.parquet", index=False)
    prediction_csv = tmp_path / "prediction.csv"
    predicted = pd.read_parquet(predictions)
    predicted["pred_masses"] = [json.dumps([71.0]), "[null]", "[]"]
    predicted.to_csv(prediction_csv, index=False)
    aligned = align_predictions(prediction_csv, load_references(reference_directory))
    assert aligned["spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
    assert np.isnan(aligned["pred_masses"].iloc[1][0])
    assert np.isnan(aligned["score"].iloc[2])


def test_scoring_cli_writes_reconcilable_figure_products(input_tables: tuple[Path, Path], tmp_path: Path):
    references, predictions = input_tables
    config = {
        "references": references.name,
        "models": {"AlphaNovo": predictions.name, "Casanovo": predictions.name},
        "output_root": "results",
        "bootstrap": {"num_replicates": 32, "seed": 19, "chunk_size": 5, "resampling_unit": "backbone"},
        "pooled_groups": {"benchmark": {"non_tryptic": ["species"]}},
    }
    path = tmp_path / "scoring.yaml"
    path.write_text(yaml.safe_dump(config))
    app = typer.Typer()
    app.command()(run)
    result = CliRunner().invoke(app, [str(path)])
    assert result.exit_code == 0, result.output
    root = tmp_path / "results"
    master = pd.read_csv(root / "master_table.csv")
    assert len(master) == 8
    assert set(master["metric"]) == set(HEADLINE_METRICS.values())
    pd.testing.assert_frame_equal(master, pd.read_parquet(root / "master_table.parquet"))
    psm = pd.read_csv(root / "psm" / "AlphaNovo_benchmark.csv")
    assert len(psm) == 3
    assert psm["emitted"].sum() == 2
    for prefix in (
        root / "bootstrap/results/benchmark/species/bootstrap",
        root / "bootstrap/results/benchmark/macro/bootstrap",
        root / "bootstrap/regimes/benchmark/non_tryptic/bootstrap",
    ):
        summary = validate_outputs(prefix)
        assert set(summary["model"]) == {"AlphaNovo", "Casanovo"}
        assert summary["n_spectra"].eq(3).all()
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
            assert np.array_equal(archive["AlphaNovo__pep_recall"], archive["Casanovo__pep_recall"])


def test_empty_prediction_populations_have_unit_precision(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["pred_masses"] = [[] for _ in range(len(frame))]
    frame.to_parquet(predictions, index=False)
    scored = score_predictions(align_predictions(predictions, load_references(references)), "AlphaNovo")
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 1.0
    assert metrics[HEADLINE_METRICS["aa_precision"]] == 1.0
    assert metrics[HEADLINE_METRICS["pep_recall"]] == 0.0


@pytest.mark.parametrize("model", ["alphanovo", "RNovA", "UnknownModel"])
def test_scoring_rejects_model_aliases_before_reading_or_writing_inputs(tmp_path, model):
    path = tmp_path / "scoring.yaml"
    path.write_text(yaml.safe_dump({"models": {"AlphaNovo": "unused", model: "unused"}}))
    with pytest.raises(ValueError, match="canonical model names"):
        run(path)
    assert not (tmp_path / "results").exists()


@pytest.fixture
def chemical_inputs(tmp_path):
    stacked = pd.read_csv("tests/test_data/conversion/mus_musculus_stacked.csv").iloc[0]
    sequences = [stacked["sequence"], "LDTEMSTWGYHHNVNK", "PEPTIDE", "PEPTIDE"]
    modifications = [stacked["mods"], "Carbamyl@Any_N-term", "", ""]
    sites = [stacked["mod_sites"], "0", "", ""]
    identities = {
        "dataset": ["benchmark"] * 4,
        "species": ["species"] * 4,
        "spectrum_id": [f"s:{index}" for index in range(4)],
    }
    references = pd.DataFrame(
        {
            **identities,
            "backbone_id": [sequence.replace("I", "L") for sequence in sequences],
            "sequence": sequences,
            "mods": modifications,
            "mod_sites": sites,
            "target_masses": [
                reference_residue_masses(sequence, mods, site).tolist()
                for sequence, mods, site in zip(sequences, modifications, sites, strict=True)
            ],
        }
    )
    labels = ["C[Ammonia-loss][Carbamidomethyl]HEGGQSYK", "+43.006LDTEMSTWGYHHNVNK", "", "PEPTLDE"]
    predictions = []
    for label in labels:
        sequence, mods, mod_sites, _ = parse_modified_sequence(label)
        predictions.append(
            reference_residue_masses(sequence, ";".join(mods), ";".join(map(str, mod_sites))).tolist()
            if sequence
            else []
        )
    reference_path = tmp_path / "references.parquet"
    prediction_path = tmp_path / "predictions.parquet"
    references.to_parquet(reference_path, index=False)
    pd.DataFrame({**identities, "pred_masses": predictions, "score": [-2.0, 0.9, np.nan, 0.7]}).iloc[::-1].to_parquet(
        prediction_path, index=False
    )
    config_path = tmp_path / "scoring.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "references": reference_path.name,
                "models": {"Casanovo": prediction_path.name},
                "output_root": "results",
                "bootstrap": {"num_replicates": 32, "seed": 19, "chunk_size": 5, "resampling_unit": "backbone"},
            }
        )
    )
    return config_path, references


def test_scoring_exports_complete_reference_chemistry(chemical_inputs):
    config, references = chemical_inputs
    output = run(config)
    scored = pd.read_csv(output / "psm/Casanovo_benchmark.csv", keep_default_na=False, na_values={"score": [""]})
    assert scored["spectrum_id"].tolist() == references["spectrum_id"].tolist()
    assert scored["is_correct"].tolist() == [True, True, False, True]
    assert scored["mods"].tolist() == references["mods"].tolist()
    assert scored["mod_sites"].tolist() == ["1;1", "0", "", ""]
    assert scored["aa_target"].sum() == references["sequence"].str.len().sum()
    assert scored["aa_predicted"].sum() == scored["aa_target"].sum() - len("PEPTIDE")
    assert scored["score"].iloc[0] == -2.0
    metrics = pd.read_csv(output / "master_table.csv").set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_recall"]] == 0.75
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 1.0
    assert metrics[HEADLINE_METRICS["aa_recall"]] == pytest.approx(
        scored["aa_matches"].sum() / scored["aa_target"].sum()
    )
