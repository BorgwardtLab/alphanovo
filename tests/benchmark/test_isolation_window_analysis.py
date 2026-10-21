"""Native-score endpoints preserve source labels, pairing and bootstrap weights."""

import csv
import json

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.benchmark.isolation_window.__main__ import app
from experiments.benchmark.isolation_window.analysis import (
    PairedDataset,
    load_pairs,
    native_curves,
    operating_points,
    paired_differences,
    score_rows,
)
from experiments.benchmark.isolation_window.analyze import analyze
from experiments.benchmark.isolation_window.inference_inputs import validate_output_root


@pytest.fixture
def pair():
    return PairedDataset(
        "species",
        "tryptic",
        np.arange(4),
        np.asarray(["AAA", "AAA", "CCC", "DDD"]),
        np.asarray([[0.8, 0.8], [0.8, 0.8], [-0.3, -0.2], [0.2, np.nan]]),
        np.asarray([[True, True], [True, True], [True, True], [True, False]]),
        np.asarray([[True, True], [False, True], [True, True], [False, False]]),
        {},
    )


@pytest.fixture
def paired_manifest(tmp_path, alphabet):
    source = tmp_path / "source/species.hdf"
    source.parent.mkdir()
    sequences = ["PEPTIDE", "RNKELNNGRL", "MASS"]
    mods, sites = ["", "Deamidated@N", ""], ["", "6", ""]
    with h5py.File(source, "w") as handle:
        for name, values in {"spec_idx": [10, 11, 12], "sequence": sequences, "mods": mods, "mod_sites": sites}.items():
            handle.create_dataset(f"library/precursor_df/{name}", data=values)
    dataset = {
        "name": "species",
        "regime": "tryptic",
        "path": str(source),
        "files": [str(source.relative_to(tmp_path))],
    }
    checkpoint = tmp_path / "checkpoint/final.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"same explicitly selected inference checkpoint")
    jobs = []
    for mode in ("ppm", "window"):
        directory = tmp_path / mode
        (directory / "results").mkdir(parents=True)
        profile = f"metadata_{mode}"
        config = {
            "ablation": {"name": "baseline"},
            "inference_ablation": {"name": profile},
            "inference": {
                "model": {"checkpoint": str(checkpoint)},
                "peak_path": str(source),
                "output_path": str(directory / "results"),
                "precursor_match_mode": mode,
                "precursor_mass_tol": 50,
                "compute_metrics": True,
            },
            "model": {"prediction_method": "beam"},
            "preprocessing": {"min_mz": 50},
            "augmentation": {"enable": False},
            "loaders": {"is_preprocessed": False},
            "data": {"dataset_type": "in_memory"},
            "training": {"seed": 42},
            "debug": {"enable": False},
        }
        text = OmegaConf.to_yaml(OmegaConf.create(config), resolve=True)
        (directory / "config.yaml").write_text(text)
        jobs.append(
            {
                "mode": mode,
                "dataset": "species",
                "config": str((directory / "config.yaml").relative_to(tmp_path)),
                "predictions": str((directory / "results/species_predictions.csv").relative_to(tmp_path)),
            }
        )
        rows = []
        for index, (sequence, mod, site) in enumerate(zip(sequences, mods, sites, strict=True)):
            truth = [alphabet.cls_idx, *alphabet.encode(sequence, mod, site), alphabet.eos_idx]
            rows.append(
                {
                    "spec_idx": 10 + index,
                    "beam_rank": 0,
                    "truth": str([*truth, alphabet.padding_idx]),
                    "peptide_prediction": str(truth if index != 2 else []),
                    "score": -0.2 if index == 1 else 0.9,
                }
            )
        if mode == "window":
            rows.reverse()
        with (directory / "results/species_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"jobs": jobs, "datasets": [dataset], "checkpoint": str(checkpoint.relative_to(tmp_path))})
    )
    return manifest


def test_native_curves_admit_ties_negatives_and_exclude_empty_predictions(pair):
    curves = native_curves(pair)
    ppm = [row for row in curves if row["mode"] == "ppm"]
    window = [row for row in curves if row["mode"] == "window"]
    assert [row["n_retained"] for row in ppm] == [0, 2, 3, 4]
    assert [row["threshold"] for row in ppm[1:]] == [0.8, 0.2, -0.3]
    assert np.isnan(ppm[0]["precision"])
    assert ppm[1]["precision"] == 0.5
    assert window[-1]["precision"] == 1
    assert window[-1]["coverage"] == 0.75
    assert window[-1]["recall"] == 0.75


def test_bootstrap_uses_shared_full_backbone_multiplicities_and_spectrum_weights(pair):
    rows, draws = paired_differences(pair, replicates=2000, seed=42)
    weights = np.random.default_rng(42).multinomial(3, np.full(3, 1 / 3), size=2000)
    spectrum_weights = weights[:, [0, 0, 1, 2]]
    denominators = spectrum_weights.sum(axis=1)
    for point_index, threshold in enumerate((0, -np.inf)):
        for mode_index in range(2):
            retained = pair.emitted[:, mode_index] & (pair.scores[:, mode_index] >= threshold)
            correct = retained & pair.correct[:, mode_index]
            np.testing.assert_allclose(
                draws[:, point_index, mode_index, 1], (spectrum_weights @ correct) / denominators
            )
            np.testing.assert_allclose(
                draws[:, point_index, mode_index, 2], (spectrum_weights @ retained) / denominators
            )
    recall = next(row for row in rows if row["operating_point"] == "all_emitted" and row["metric"] == "recall")
    assert recall["delta_pp"] == 25
    assert recall["n_backbones"] == 3
    expected = np.quantile((draws[:, 1, 1, 1] - draws[:, 1, 0, 1]) * 100, [0.025, 0.975])
    assert [recall["lower_pp"], recall["upper_pp"]] == pytest.approx(expected)


def test_undefined_precision_replicates_are_counted_and_invalidate_interval(pair):
    rows, draws = paired_differences(pair, replicates=2000, seed=42)
    precision = next(row for row in rows if row["operating_point"] == "score_ge_zero" and row["metric"] == "precision")
    undefined = ~np.isfinite(draws[:, 0, :, 0]).all(axis=1)
    assert undefined.any()
    assert precision["undefined_replicates"] == int(undefined.sum())
    assert precision["status"] == "undefined_precision_replicates"
    assert np.isnan(precision["lower_pp"])
    assert draws.shape[0] == 2000


def test_hdf_pairing_uses_authoritative_unmodified_backbones_and_ungated_correctness(paired_manifest):
    pairs, audit = load_pairs(paired_manifest)
    pair = pairs[0]
    assert pair.spectrum_ids.tolist() == [10, 11, 12]
    assert pair.backbones.tolist() == ["PEPTLDE", "RNKELNNGRL", "MASS"]
    assert pair.correct.tolist() == [[True, True], [True, True], [False, False]]
    assert pair.emitted.tolist() == [[True, True], [True, True], [False, False]]
    assert pair.metadata["modes"]["ppm"]["correct_negative_score"] == 1
    assert audit["constructor"].endswith("Alphabet()")


def test_operating_points_keep_full_spectrum_denominator(pair):
    points = operating_points(pair)
    ppm_all = next(point for point in points if point["mode"] == "ppm" and point["operating_point"] == "all_emitted")
    window_zero = next(
        point for point in points if point["mode"] == "window" and point["operating_point"] == "score_ge_zero"
    )
    assert ppm_all["n_spectra"] == 4
    assert ppm_all["n_correct"] == 2
    assert ppm_all["recall"] == 0.5
    assert window_zero["n_spectra"] == 4
    assert window_zero["n_retained"] == 2
    assert window_zero["precision"] == 1
    assert window_zero["recall"] == 0.5
    assert window_zero["coverage"] == 0.5


def test_data_analysis_writes_pairing_tables_and_draws_without_figures(paired_manifest, tmp_path):
    output = tmp_path / "derived"
    result = CliRunner().invoke(app, ["analyze", "--config", str(paired_manifest), "--output", str(output)])
    assert result.exit_code == 0, result.output
    report_path = output / "analysis.json"
    report = json.loads(report_path.read_text())
    assert report["bootstrap"]["unit"] == "unmodified_I_to_L_backbone"
    assert report["bootstrap"]["replicates"] == 2000
    assert report["bootstrap"]["seed"] == 42
    assert report["datasets"][0]["n_spectra"] == 3
    assert report["datasets"][0]["exact_source_truth_pairing"] is True
    assert set(report["artifacts"]) == {"curves.csv", "operating_points.csv", "differences.csv", "paired_spectra.csv"}
    with np.load(output / "paired_replicates.npz") as replicates:
        assert replicates["species"].shape == (2000, 2, 2, 3)
    with (output / "paired_spectra.csv").open(newline="") as handle:
        spectra = list(csv.DictReader(handle))
    assert [int(spectrum["spec_idx"]) for spectrum in spectra] == [10, 11, 12]
    assert spectra[1]["backbone"] == "RNKELNNGRL"
    assert spectra[1]["ppm_correct"] == "True"
    assert float(spectra[1]["ppm_score"]) < 0
    assert not any(path.suffix in {".png", ".svg", ".pdf"} for path in output.iterdir())
    with pytest.raises(FileExistsError):
        analyze(paired_manifest, output)


def test_configured_paths_work_from_other_directory_without_checkpoint_or_execution_receipts(
    paired_manifest, monkeypatch
):
    record = json.loads(paired_manifest.read_text())
    (paired_manifest.parent / record["checkpoint"]).unlink()
    monkeypatch.chdir(paired_manifest.parent / "source")
    pairs, _description = load_pairs(paired_manifest)
    assert pairs[0].spectrum_ids.tolist() == [10, 11, 12]


def test_inference_yaml_paths_resolve_from_the_yaml_directory(paired_manifest):
    record = json.loads(paired_manifest.read_text())
    for job in record["jobs"]:
        path = paired_manifest.parent / job["config"]
        config = OmegaConf.load(path)
        config.inference.model.checkpoint = "../checkpoint/final.ckpt"
        config.inference.peak_path = "../source/species.hdf"
        OmegaConf.save(config, path)
    pairs, _description = load_pairs(paired_manifest)
    assert pairs[0].correct.tolist() == [[True, True], [True, True], [False, False]]


def test_pairing_rejects_incomplete_spectrum_coverage(paired_manifest):
    record = json.loads(paired_manifest.read_text())
    predictions = paired_manifest.parent / record["jobs"][1]["predictions"]
    with predictions.open(newline="") as handle:
        spectra = list(csv.DictReader(handle))
    with predictions.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(spectra[0]))
        writer.writeheader()
        writer.writerows(spectra[:-1])
    with pytest.raises(ValueError, match="Exact prediction/source spectrum coverage differs"):
        load_pairs(paired_manifest)


def test_pairing_rejects_changed_scientific_settings(paired_manifest):
    record = json.loads(paired_manifest.read_text())
    job = record["jobs"][1]
    path = paired_manifest.parent / job["config"]
    config = OmegaConf.load(path)
    config.inference.precursor_mass_tol = 25
    text = OmegaConf.to_yaml(config, resolve=True)
    path.write_text(text)
    with pytest.raises(ValueError, match="Paired settings differ beyond precursor_match_mode"):
        load_pairs(paired_manifest)


def test_saved_truth_must_match_authoritative_source(alphabet):
    truth = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    different = [alphabet.cls_idx, *alphabet.encode("MASS", "", ""), alphabet.eos_idx]
    spectrum = {"spec_idx": 1, "truth": str(different), "peptide_prediction": str(different), "score": -1}
    with pytest.raises(ValueError, match="Saved truth differs from encoded source reference"):
        score_rows([spectrum], alphabet, {1: tuple(truth)})


def test_emitted_prediction_requires_finite_native_score(alphabet):
    truth = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    spectrum = {"spec_idx": 1, "truth": str(truth), "peptide_prediction": str(truth), "score": float("nan")}
    with pytest.raises(ValueError, match="Every emitted prediction must have a finite native score"):
        score_rows([spectrum], alphabet, {1: tuple(truth)})


def test_output_cannot_overwrite_source_through_symlink(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="Input source data is read-only"):
        validate_output_root(alias / "derived", [{"path": str(source)}])
