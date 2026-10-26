import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer
import yaml
from typer.testing import CliRunner

from alphanovo.peptides import parse_modified_sequence, reference_residue_masses
from experiments.benchmark.analysis import HEADLINE_METRICS, score_predictions, summarize_scores
from experiments.benchmark.bootstrap_metrics import validate_outputs
from experiments.benchmark.curve_products import curve_settings, load_pr_catalog
from experiments.benchmark.pr_reporting import PrCurveRequirements, load_regime_pr_curves, load_species_pr_curves
from experiments.benchmark.score import run
from experiments.benchmark.score_species import run as run_species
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


@pytest.mark.parametrize("change", ["extra", "duplicate"])
def test_prediction_identities_must_belong_to_reference(input_tables: tuple[Path, Path], change: str):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    if change == "extra":
        frame = pd.concat([frame, frame.iloc[[0]].assign(spectrum_id="s:extra")], ignore_index=True)
    else:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="outside the reference cohort|duplicate spectrum"):
        align_predictions(predictions, load_references(references))


@pytest.mark.parametrize("retained", [[0], []])
def test_missing_predictions_remain_reference_misses(input_tables: tuple[Path, Path], retained: list[int]):
    references, predictions = input_tables
    pd.read_parquet(predictions).iloc[retained].to_parquet(predictions, index=False)
    scored = score_predictions(align_predictions(predictions, load_references(references)), "AlphaNovo")
    assert scored["spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
    assert scored["aa_target"].tolist() == [1, 1, 1]
    assert scored["emitted"].tolist() == [bool(retained), False, False]
    assert scored["is_correct"].tolist() == [bool(retained), False, False]
    assert scored.loc[~scored["emitted"], "score"].isna().all()
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_recall"]] == pytest.approx(len(retained) / 3)
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 1.0


@pytest.mark.parametrize("change", ["missing_file", "missing_column", "unreadable_file"])
def test_invalid_prediction_artifacts_do_not_become_abstentions(input_tables: tuple[Path, Path], change: str):
    references, predictions = input_tables
    if change == "missing_file":
        predictions.unlink()
    elif change == "missing_column":
        pd.read_parquet(predictions).drop(columns="pred_masses").to_parquet(predictions, index=False)
    else:
        predictions.write_text("not a Parquet file")
    with pytest.raises((OSError, ValueError)):
        align_predictions(predictions, load_references(references))


def test_incorrect_emission_flag_is_rejected(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["emitted"] = [True, False, False]
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="emission flags"):
        align_predictions(predictions, load_references(references))


@pytest.mark.parametrize("target", [[], [None], [float("inf")], [0.0], [-1.0], [71.0, 71.0]])
def test_reference_chemistry_cannot_be_missing(input_tables: tuple[Path, Path], target: list[float]):
    references, _ = input_tables
    frame = pd.read_parquet(references)
    frame["target_masses"] = [target, *frame["target_masses"].iloc[1:].tolist()]
    frame.to_parquet(references, index=False)
    with pytest.raises(ValueError, match="reference masses|infinity|peptide lengths differ"):
        load_references(references)


@pytest.mark.parametrize("change", ["duplicate", "empty", "blank_identity"])
def test_invalid_reference_populations_fail(input_tables: tuple[Path, Path], change: str):
    references, _ = input_tables
    frame = pd.read_parquet(references)
    if change == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif change == "empty":
        frame = frame.iloc[:0]
    else:
        frame.loc[0, "spectrum_id"] = ""
    frame.to_parquet(references, index=False)
    with pytest.raises(ValueError, match="duplicate spectrum|no spectra|nonempty strings"):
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


@pytest.fixture
def scoring_config(input_tables: tuple[Path, Path], tmp_path: Path) -> Path:
    references, predictions = input_tables
    config = {
        "references": references.name,
        "models": {"AlphaNovo": predictions.name, "Casanovo": predictions.name},
        "output_root": "results",
        "bootstrap": {"num_replicates": 32, "seed": 19, "chunk_size": 5, "resampling_unit": "backbone"},
        "curves": {
            "n_points": 10,
            "workers": 1,
            "bootstrap": {"num_replicates": 32, "seed": 19, "confidence_level": 0.95},
        },
        "pooled_groups": {"benchmark": {"non_tryptic": ["species"]}},
    }
    path = tmp_path / "scoring.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_scoring_cli_writes_reconcilable_figure_products(scoring_config: Path, tmp_path: Path):
    app = typer.Typer()
    app.command()(run)
    result = CliRunner().invoke(app, [str(scoring_config)])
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


@pytest.mark.parametrize("kind", ["species", "regimes"])
def test_saved_curves_preserve_canonical_calculation(scoring_config: Path, kind: str):
    output = run(scoring_config)
    settings = curve_settings(yaml.safe_load(scoring_config.read_text())["curves"])
    group = "species" if kind == "species" else "non_tryptic"
    saved = load_pr_catalog(
        output, {"benchmark": [group]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {group: 3}}, kind=kind
    )
    frame = saved.curves["benchmark"][group]["AlphaNovo"]
    if kind == "species":
        catalog = load_species_pr_curves(
            output,
            {"benchmark": ["species"]},
            [],
            settings,
            PrCurveRequirements(
                expected_species={"benchmark": ["species"]}, expected_models={"benchmark": ["AlphaNovo"]}
            ),
        )
        expected = catalog.curves["benchmark"][group]["AlphaNovo"]
    else:
        expected = load_regime_pr_curves(output, "benchmark", [(group, ["species"])], ["AlphaNovo"], settings)[group][
            "AlphaNovo"
        ]
        expected.attrs["species_members"] = ["species"]
    pd.testing.assert_frame_equal(frame, expected, check_exact=True)
    assert frame.attrs == expected.attrs
    assert frame.attrs["n_total"] == 3
    assert frame["coverage"].max() == pytest.approx(2 / 3)
    assert saved.availability["status"].tolist() == ["observed"]


@pytest.mark.parametrize("change", ["population", "settings", "missing_curve", "duplicate_availability"])
def test_saved_curve_products_reject_inconsistent_inputs(scoring_config: Path, change: str):
    output = run(scoring_config)
    directory = output / "curves"
    if change in {"population", "duplicate_availability"}:
        path = directory / "availability.csv"
        frame = pd.read_csv(path)
        if change == "population":
            frame["n_total"] = 2
        else:
            frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        frame.to_csv(path, index=False)
    elif change == "settings":
        path = directory / "settings.json"
        settings = json.loads(path.read_text())
        settings["bootstrap"]["seed"] += 1
        path.write_text(json.dumps(settings))
    else:
        (directory / "benchmark/AlphaNovo/species.csv").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        load_pr_catalog(output, {"benchmark": ["species"]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {"species": 3}})


@pytest.mark.parametrize("confidence", [True, False])
def test_analysis_keeps_unavailable_curves_and_full_denominators(
    scoring_config: Path, input_tables: tuple[Path, Path], *, confidence: bool
):
    _references, predictions = input_tables
    frame = pd.read_parquet(predictions).iloc[:0]
    if not confidence:
        frame = frame.drop(columns="score")
    frame.to_parquet(predictions, index=False)
    output = run(scoring_config)
    saved = load_pr_catalog(
        output, {"benchmark": ["species"]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {"species": 3}}
    )
    assert saved.curves["benchmark"]["species"] == {}
    assert saved.availability["status"].tolist() == ["insufficient_variation" if confidence else "unsweepable"]
    assert saved.availability["n_total"].tolist() == [3]
    metrics = pd.read_csv(output / "master_table.csv")
    assert metrics.loc[metrics["metric"].eq(HEADLINE_METRICS["pep_recall"]), "value"].eq(0).all()
    summary = validate_outputs(output / "bootstrap/results/benchmark/species/bootstrap")
    assert summary["n_spectra"].eq(3).all()
    with pytest.raises(ValueError, match="population"):
        load_pr_catalog(output, {"benchmark": ["species"]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {"species": 2}})


def test_suite_and_species_analysis_share_scientific_products(scoring_config: Path):
    suite = run(scoring_config)
    species = run_species(scoring_config, "benchmark", "species")
    for relative in ("master_table.csv", "psm/AlphaNovo_benchmark.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(suite / relative), pd.read_csv(species / relative))
    relative = "bootstrap/results/benchmark/species/bootstrap.npz"
    with np.load(suite / relative) as full, np.load(species / relative) as selected:
        for key in full:
            np.testing.assert_array_equal(full[key], selected[key])
    arguments = ({"benchmark": ["species"]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {"species": 3}})
    full = load_pr_catalog(suite, *arguments).curves["benchmark"]["species"]["AlphaNovo"]
    selected = load_pr_catalog(species, *arguments).curves["benchmark"]["species"]["AlphaNovo"]
    pd.testing.assert_frame_equal(full, selected, check_exact=True)


@pytest.mark.parametrize("section", ["curves", "bootstrap"])
def test_analysis_requires_explicit_scientific_settings(scoring_config: Path, section: str):
    config = yaml.safe_load(scoring_config.read_text())
    settings = config["curves"]["bootstrap"] if section == "curves" else config["bootstrap"]
    del settings["seed"]
    scoring_config.write_text(yaml.safe_dump(config))
    with pytest.raises(KeyError, match="seed"):
        run(scoring_config)
    assert not (scoring_config.parent / "results").exists()


def test_analysis_requires_fresh_output_and_preserves_existing_results(scoring_config: Path):
    output = scoring_config.parent / "results"
    output.mkdir()
    marker = output / "master_table.csv"
    marker.write_text("existing analysis\n")
    with pytest.raises(FileExistsError):
        run(scoring_config)
    assert marker.read_text() == "existing analysis\n"
    assert list(output.iterdir()) == [marker]


def test_species_cli_scores_complete_declared_cohort(scoring_config: Path, input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(references)
    pd.concat([frame, frame.iloc[[0]].assign(species="another_species")], ignore_index=True).to_parquet(
        references, index=False
    )
    pd.read_parquet(predictions).iloc[[0]].to_parquet(predictions, index=False)
    app = typer.Typer()
    app.command()(run_species)
    result = CliRunner().invoke(app, [str(scoring_config), "--dataset", "benchmark", "--species", "species"])
    assert result.exit_code == 0, result.output
    output = scoring_config.parent / "results/species/benchmark/species"
    for model in ("AlphaNovo", "Casanovo"):
        scored = pd.read_csv(output / "psm" / f"{model}_benchmark.csv")
        assert scored["spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
        assert scored["is_correct"].tolist() == [True, False, False]
    metrics = pd.read_csv(output / "master_table.csv")
    assert metrics.loc[metrics["metric"].eq(HEADLINE_METRICS["pep_recall"]), "value"].tolist() == pytest.approx(
        [1 / 3, 1 / 3]
    )
    assert (output / "bootstrap/results/benchmark/species/bootstrap.csv").is_file()
    catalog = load_pr_catalog(
        output, {"benchmark": ["species"]}, {"benchmark": ["AlphaNovo", "Casanovo"]}, {"benchmark": {"species": 3}}
    )
    assert catalog.availability["status"].eq("insufficient_variation").all()
    assert catalog.availability["n_total"].eq(3).all()


@pytest.mark.parametrize(("dataset", "species"), [("missing", "species"), ("benchmark", "missing")])
def test_species_cli_rejects_unknown_cohorts(scoring_config: Path, dataset: str, species: str):
    with pytest.raises(ValueError, match="reference cohort contains no spectra"):
        run_species(scoring_config, dataset, species)
    assert not (scoring_config.parent / "results").exists()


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
                "curves": {
                    "n_points": 10,
                    "workers": 1,
                    "bootstrap": {"num_replicates": 32, "seed": 19, "confidence_level": 0.95},
                },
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
