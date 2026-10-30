import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import typer
import yaml
from typer.testing import CliRunner

from alphanovo.peptides import format_sequence_with_mods, parse_modified_sequence, reference_residue_masses
from alphanovo.utils.mass_metrics import mass_precision_recall
from alphanovo.utils.metrics import MassPrecisionRecall, MassPrecisionRecallBatched
from experiments.benchmark.bootstrap_metrics import COUNT_COLUMNS, _reduce, bootstrap_group, validate_outputs
from experiments.benchmark.curve_products import curve_settings, load_pr_catalog
from experiments.benchmark.evaluation import ENTRY_KEYS, align_predictions, load_references
from experiments.benchmark.pr_reporting import (
    PrCurveRequirements,
    load_regime_pr_curves,
    load_species_pr_curves,
    pr_curve,
)
from experiments.benchmark.score import run
from experiments.benchmark.scoring import HEADLINE_METRICS, score_predictions, summarize_scores


def _write_reference_table(path, labels):
    annotations = [parse_modified_sequence(label) for label in labels]
    pd.DataFrame(
        {
            "input_file": "prepared.hdf",
            "input_entry_id": [str(index) for index in range(len(labels))],
            "source_file": "original.raw",
            "source_spectrum_id": [f"s:{index}" for index in range(len(labels))],
            "sequence": [sequence for sequence, _, _, _ in annotations],
            "mods": [";".join(mods) for _, mods, _, _ in annotations],
            "mod_sites": [";".join(map(str, sites)) for _, _, sites, _ in annotations],
        }
    ).to_parquet(path, index=False)


def _entries(path):
    return [{"path": str(path), "dataset": "benchmark", "species": "species"}]


@pytest.fixture
def input_tables(tmp_path: Path) -> tuple[Path, Path]:
    identities = {
        "dataset": ["benchmark"] * 3,
        "species": ["species"] * 3,
        "input_file": ["prepared.hdf"] * 3,
        "input_entry_id": ["0", "1", "2"],
        "source_file": ["original.raw"] * 3,
        "source_spectrum_id": ["s:0", "s:1", "s:2"],
    }
    predictions = pd.DataFrame({**identities, "pred_masses": [[71.0], [None], []], "score": [-2.0, 0.8, np.nan]})
    reference_path, prediction_path = tmp_path / "references.parquet", tmp_path / "predictions.parquet"
    _write_reference_table(reference_path, ["A", "C", "D"])
    predictions.to_parquet(prediction_path, index=False)
    return reference_path, prediction_path


@pytest.fixture(params=["csv", "parquet"])
def repeated_reference_input(request, tmp_path):
    records = pd.DataFrame(
        [
            ("prepared.hdf", "0", "original.raw", "0007", "A", "", ""),
            ("prepared.hdf", "1", "original.raw", "0007", "C", "", ""),
            ("other.hdf", "0", "other.raw", "0007", "C", "", ""),
        ],
        columns=["input_file", "input_entry_id", "source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"],
    )
    path = tmp_path / f"references.{request.param}"
    if request.param == "csv":
        records.to_csv(path, index=False)
    else:
        records.to_parquet(path, index=False)
    return _entries(path), records


def test_references_preserve_prepared_population(repeated_reference_input):
    entries, records = repeated_reference_input
    references = load_references(entries)
    pd.testing.assert_frame_equal(references[records.columns], records)
    with pytest.raises(ValueError, match="duplicate benchmark entry"):
        load_references(entries * 2)


@pytest.mark.parametrize("missing_prediction", [False, True])
def test_each_distinct_label_survives_scoring_and_bootstrap(repeated_reference_input, tmp_path, *, missing_prediction):
    entries, _ = repeated_reference_input
    references = load_references(entries)
    predictions = references[[*ENTRY_KEYS, "target_masses"]].rename(columns={"target_masses": "pred_masses"})
    predictions["pred_masses"] = [[71.037113805], [71.037113805], [103.009184505]]
    predictions["score"] = [0.9, 0.8, 0.7]
    if missing_prediction:
        predictions = predictions.iloc[1:]
    path = tmp_path / "predictions.parquet"
    predictions.iloc[::-1].to_parquet(path, index=False)
    aligned = align_predictions(path, references)
    pd.testing.assert_frame_equal(aligned[ENTRY_KEYS], references[ENTRY_KEYS])
    scored = score_predictions(aligned, "AlphaNovo")
    assert scored["is_correct"].tolist() == [not missing_prediction, False, True]
    assert scored["emitted"].tolist() == [not missing_prediction, True, True]
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_recall"]] == pytest.approx((1 if missing_prediction else 2) / 3)
    assert metrics[HEADLINE_METRICS["pep_precision"]] == pytest.approx(1 / 2 if missing_prediction else 2 / 3)
    prefix = tmp_path / "bootstrap"
    summary = bootstrap_group({"AlphaNovo": scored, "Casanovo": scored}, prefix, num_replicates=64, seed=7)
    assert summary.n_psms.eq(3).all()
    assert summary.n_spectra.eq(2).all()
    assert summary.n_backbones.eq(2).all()
    recall = summary.loc[summary.metric.eq("pep_recall"), "point"]
    assert recall.eq(metrics[HEADLINE_METRICS["pep_recall"]]).all()
    with np.load(prefix.with_suffix(".npz")) as draws:
        np.testing.assert_array_equal(draws["AlphaNovo__pep_recall"], draws["Casanovo__pep_recall"])
        assert len(np.unique(draws["AlphaNovo__pep_recall"])) > 1


@pytest.fixture
def metric_comparison_inputs(alphabet):
    sequences = ["ACD", "ACD", "ACD", "ACD", "Q", "AM"]
    targets = [
        torch.tensor(alphabet.encode(sequence, "Acetyl@Any_N-term" if index == 0 else "", "0" if index == 0 else ""))
        for index, sequence in enumerate(sequences)
    ]
    predictions = [
        targets[0],
        torch.tensor(alphabet.encode("AC", "", "")),
        torch.tensor([alphabet.tok_to_idx["A"], alphabet.unk_idx, alphabet.tok_to_idx["D"]]),
        torch.tensor([], dtype=torch.long),
        torch.tensor(alphabet.encode("K", "", "")),
        targets[-1],
    ]
    aligned = pd.DataFrame(
        {
            "dataset": "benchmark",
            "species": "species",
            "source_file": "original.raw",
            "source_spectrum_id": [f"s:{index}" for index in range(len(sequences))],
            "backbone_id": sequences,
            "target_masses": alphabet.residue_mass_rows(targets),
            "pred_masses": alphabet.residue_mass_rows(predictions),
        }
    )
    return targets, predictions, aligned


@pytest.mark.parametrize("confidence", [None, [-2.0, np.nan, 0.2, 0.8, 0.4, 0.5]])
def test_benchmark_and_token_adapters_share_mass_precision_recall(alphabet, metric_comparison_inputs, confidence):
    targets, predictions, aligned = metric_comparison_inputs
    conf = None if confidence is None else torch.tensor(confidence)
    if confidence is not None:
        aligned["score"] = confidence
    expected = {"aa_prec": 9 / 11, "aa_recall": 9 / 15, "pep_recall": 3 / 6, "pep_precision": 3 / 5}
    masses = aligned["target_masses"].tolist(), aligned["pred_masses"].tolist()
    metric = MassPrecisionRecall(alphabet)
    results = [
        metric.compute_unbatched(predictions, targets, conf=conf),
        metric.compute_masses(masses[1], masses[0], conf=conf),
        mass_precision_recall(*masses),
    ]
    batched = MassPrecisionRecallBatched(alphabet)
    batched.update(predictions[:2], targets[:2])
    batched.update_masses(masses[1][2:], masses[0][2:])
    results.append({name: float(value) for name, value in batched.compute().items()})
    scored = score_predictions(aligned, "AlphaNovo")
    assert scored["aa_matches"].tolist() == [3, 2, 1, 0, 1, 2]
    assert scored["is_correct"].tolist() == [True, False, False, False, True, True]
    summary = summarize_scores(scored).set_index("metric")["value"]
    results.append(
        {"aa_prec" if name == "aa_precision" else name: summary[column] for name, column in HEADLINE_METRICS.items()}
    )
    for result in results:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("weights", [[1, 3, 2, 0, 1, 4], [0, 0, 0, 3, 0, 0], [0] * 6])
@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_weighted_reduction_matches_explicitly_repeated_spectra(metric_comparison_inputs, weights, scale):
    _, _, aligned = metric_comparison_inputs
    scored = score_predictions(aligned, "AlphaNovo")
    arrays = {name: scored[name].to_numpy() for name in COUNT_COLUMNS}
    actual = _reduce(arrays, np.array(weights) * scale)
    repeated = aligned.iloc[np.repeat(np.arange(len(aligned)), weights)]
    expected = mass_precision_recall(repeated["target_masses"].tolist(), repeated["pred_masses"].tolist())
    assert actual == pytest.approx(
        {"aa_precision" if name == "aa_prec" else name: value for name, value in expected.items()}, nan_ok=True
    )


def test_scores_keep_invalid_emissions_and_negative_confidence(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    scored = score_predictions(align_predictions(predictions, load_references(_entries(references))), "AlphaNovo")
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


@pytest.mark.parametrize("confidence", [np.nan, 0.99])
def test_discarded_unknown_prediction_is_an_abstention_with_identity(input_tables, confidence):
    reference_path, prediction_path = input_tables
    predictions = pd.read_parquet(prediction_path)
    masses = predictions["pred_masses"].tolist()
    masses[1] = []
    predictions["pred_masses"] = masses
    predictions.loc[1, "score"] = confidence
    predictions["discarded_unk"] = [False, True, False]
    references = load_references(_entries(reference_path))
    scored = score_predictions(align_predictions(predictions, references), "AlphaNovo")
    assert scored["source_spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
    assert scored["discarded_unk"].tolist() == [False, True, False]
    assert scored["aa_target"].tolist() == [1, 1, 1]
    assert scored["aa_predicted"].tolist() == [1, 0, 0]
    assert scored["aa_matches"].tolist() == [1, 0, 0]
    assert scored["emitted"].tolist() == [True, False, False]
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert set(metrics.index) == set(HEADLINE_METRICS.values())
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 1.0
    assert metrics[HEADLINE_METRICS["aa_precision"]] == 1.0
    assert metrics[HEADLINE_METRICS["pep_recall"]] == pytest.approx(1 / 3)
    assert metrics[HEADLINE_METRICS["aa_recall"]] == pytest.approx(1 / 3)
    recall, precision, thresholds = pr_curve(scored)
    assert recall.tolist() == pytest.approx([1 / 3])
    assert precision.tolist() == [1.0]
    assert thresholds.tolist() == [-2.0]


def test_predictions_align_by_identity_and_cannot_replace_targets(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions).iloc[::-1]
    frame["target_masses"] = [[999.0]] * len(frame)
    frame.to_parquet(predictions, index=False)
    aligned = align_predictions(predictions, load_references(_entries(references)))
    assert aligned["source_spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
    assert aligned["target_masses"].tolist() == load_references(_entries(references))["target_masses"].tolist()
    assert aligned["pred_masses"].iloc[0] == [71.0]


@pytest.mark.parametrize("confidence", [-np.inf, np.inf])
def test_native_infinite_confidence_remains_an_emitted_error(input_tables: tuple[Path, Path], confidence: float):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["score"] = [-2.0, confidence, np.nan]
    frame.to_parquet(predictions, index=False)
    scored = score_predictions(align_predictions(predictions, load_references(_entries(references))), "RNoVA")
    assert scored["emitted"].tolist() == [True, True, False]
    assert scored["score"].iloc[1] == confidence
    metrics = summarize_scores(scored).set_index("metric")["value"]
    assert metrics[HEADLINE_METRICS["pep_precision"]] == 0.5


@pytest.mark.parametrize("change", ["extra", "duplicate"])
def test_prediction_identities_must_belong_to_reference(input_tables: tuple[Path, Path], change: str):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    if change == "extra":
        frame = pd.concat([frame, frame.iloc[[0]].assign(input_entry_id="extra")], ignore_index=True)
    else:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="outside the reference cohort|duplicate benchmark entry"):
        align_predictions(predictions, load_references(_entries(references)))


@pytest.mark.parametrize("retained", [[0], []])
def test_missing_predictions_remain_reference_misses(input_tables: tuple[Path, Path], retained: list[int]):
    references, predictions = input_tables
    pd.read_parquet(predictions).iloc[retained].to_parquet(predictions, index=False)
    scored = score_predictions(align_predictions(predictions, load_references(_entries(references))), "AlphaNovo")
    assert scored["source_spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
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
        align_predictions(predictions, load_references(_entries(references)))


def test_incorrect_emission_flag_is_rejected(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["emitted"] = [True, False, False]
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="emission flags"):
        align_predictions(predictions, load_references(_entries(references)))


@pytest.mark.parametrize(
    ("sequence", "mods", "sites"),
    [("", "", ""), ("M", "Unknown@M", "1"), ("A", "Oxidation@M", "1"), ("A", "MassShift:+nan@A", "1")],
)
def test_reference_chemistry_cannot_be_missing(input_tables, sequence, mods, sites):
    references, _ = input_tables
    frame = pd.read_parquet(references)
    frame.loc[0, ["sequence", "mods", "mod_sites"]] = [sequence, mods, sites]
    frame.to_parquet(references, index=False)
    with pytest.raises(ValueError):
        load_references(_entries(references))


@pytest.mark.parametrize("change", ["empty", "blank_identity"])
def test_invalid_reference_populations_fail(input_tables, change):
    references, _ = input_tables
    frame = pd.read_parquet(references)
    if change == "empty":
        frame = frame.iloc[:0]
    else:
        frame.loc[0, "input_entry_id"] = ""
    frame.to_parquet(references, index=False)
    with pytest.raises(ValueError):
        load_references(_entries(references))


def test_csv_and_partitioned_parquet_share_the_contract(input_tables, tmp_path):
    references, predictions = input_tables
    directory = tmp_path / "prediction_parts"
    directory.mkdir()
    frame = pd.read_parquet(predictions)
    frame.iloc[:1].to_parquet(directory / "a.parquet", index=False)
    frame.iloc[1:].to_parquet(directory / "b.parquet", index=False)
    predicted = frame.copy()
    predicted["pred_masses"] = [json.dumps([71.0]), "[null]", "[]"]
    csv = tmp_path / "prediction.csv"
    predicted.to_csv(csv, index=False)
    reference_frame = load_references(_entries(references))
    for source in (csv, directory):
        aligned = align_predictions(source, reference_frame)
        assert aligned["source_spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
        assert np.isnan(aligned["pred_masses"].iloc[1][0])
        assert np.isnan(aligned["score"].iloc[2])


@pytest.fixture
def scoring_config(input_tables: tuple[Path, Path], tmp_path: Path) -> Path:
    references, predictions = input_tables
    config = {
        "references": _entries(references),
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


def test_scoring_cli_writes_reconcilable_figure_products(scoring_config: Path, input_tables, tmp_path: Path):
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
        assert summary["n_psms"].eq(3).all()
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
    assert summary["n_psms"].eq(3).all()
    with pytest.raises(ValueError, match="population"):
        load_pr_catalog(output, {"benchmark": ["species"]}, {"benchmark": ["AlphaNovo"]}, {"benchmark": {"species": 2}})


def test_suite_and_species_analysis_share_scientific_products(scoring_config: Path):
    suite = run(scoring_config)
    species = run(scoring_config, "benchmark", "species")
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
    config = yaml.safe_load(scoring_config.read_text())
    config["references"].append({**_entries(references)[0], "species": "another_species"})
    scoring_config.write_text(yaml.safe_dump(config))
    pd.read_parquet(predictions).iloc[[0]].to_parquet(predictions, index=False)
    app = typer.Typer()
    app.command()(run)
    result = CliRunner().invoke(app, [str(scoring_config), "--dataset", "benchmark", "--species", "species"])
    assert result.exit_code == 0, result.output
    output = scoring_config.parent / "results/species/benchmark/species"
    for model in ("AlphaNovo", "Casanovo"):
        scored = pd.read_csv(output / "psm" / f"{model}_benchmark.csv")
        assert scored["source_spectrum_id"].tolist() == ["s:0", "s:1", "s:2"]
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
    with pytest.raises(ValueError, match="reference cohort contains no PSMs"):
        run(scoring_config, dataset, species)
    assert not (scoring_config.parent / "results").exists()


def test_empty_prediction_populations_have_unit_precision(input_tables: tuple[Path, Path]):
    references, predictions = input_tables
    frame = pd.read_parquet(predictions)
    frame["pred_masses"] = [[] for _ in range(len(frame))]
    frame.to_parquet(predictions, index=False)
    scored = score_predictions(align_predictions(predictions, load_references(_entries(references))), "AlphaNovo")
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
        "input_file": ["prepared.hdf"] * 4,
        "input_entry_id": [str(index) for index in range(4)],
        "source_file": ["original.raw"] * 4,
        "source_spectrum_id": [f"s:{index}" for index in range(4)],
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
    _write_reference_table(
        reference_path,
        [
            format_sequence_with_mods(sequence, mods, site)
            for sequence, mods, site in zip(sequences, modifications, sites, strict=True)
        ],
    )
    pd.DataFrame({**identities, "pred_masses": predictions, "score": [-2.0, 0.9, np.nan, 0.7]}).iloc[::-1].to_parquet(
        prediction_path, index=False
    )
    config_path = tmp_path / "scoring.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "references": _entries(reference_path),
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
    assert scored["source_spectrum_id"].tolist() == references["source_spectrum_id"].tolist()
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


@pytest.mark.parametrize("annotation", ["peptide", "structured"])
def test_public_scoring_requires_producer_masses(input_tables, annotation):
    reference_path, prediction_path = input_tables
    predictions = pd.read_parquet(prediction_path).drop(columns="pred_masses")
    if annotation == "peptide":
        predictions["peptide"] = "A"
    else:
        predictions["prediction_sequence"] = "A"
        predictions["prediction_mods"] = ""
        predictions["prediction_mod_sites"] = ""
    with pytest.raises(ValueError, match="missing columns:.*pred_masses"):
        align_predictions(predictions, load_references(_entries(reference_path)))


@pytest.mark.parametrize("option", ["--dataset", "--species"])
def test_scoring_cli_requires_both_cohort_identifiers(scoring_config, option):
    app = typer.Typer()
    app.command()(run)
    result = CliRunner().invoke(app, [str(scoring_config), option, "benchmark"])
    assert result.exit_code != 0
    assert not (scoring_config.parent / "results").exists()
