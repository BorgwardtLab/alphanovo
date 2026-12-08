"""Score endpoints preserve source labels, pairing and bootstrap weights."""

import csv
import json

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from experiments.ablations.isolation_window.analysis import (
    PairedDataset,
    load_pairs,
    operating_points,
    paired_differences,
)
from experiments.ablations.isolation_window.analyze_predictions import analyze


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
def paired_manifest(tmp_path, alphabet, hydra_config):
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
        "dataset_type": "in_memory",
        "is_preprocessed": False,
        "files": [str(source)],
    }
    checkpoint = tmp_path / "checkpoint/final.ckpt"
    checkpoint.parent.mkdir()
    torch.save({"alphanovo_alphabet": alphabet.checkpoint_state()}, checkpoint)
    jobs = []
    for mode in ("ppm", "window"):
        directory = tmp_path / mode
        output = directory / "predictions"
        output.mkdir(parents=True)
        profile = "metadata_ppm" if mode == "ppm" else "holdouts"
        config = hydra_config(
            "inference",
            overrides=[
                "+ablations/training=baseline",
                f"+ablations/inference={profile}",
                f"inference.model.checkpoint={json.dumps(str(checkpoint))}",
                f"inference.peak_path={json.dumps(str(source))}",
                f"inference.output_path={json.dumps(str(output))}",
                "data.dataset_type=in_memory",
                "loaders.is_preprocessed=false",
                f"logs.path={json.dumps(str(directory))}",
            ],
        )
        OmegaConf.save(config, directory / "config.yaml", resolve=True)
        jobs.append(
            {
                "variant": "baseline",
                "profile": profile,
                "dataset": "species",
                "destination": str(directory),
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
                    "uncalibrated_score": -0.2 if index == 1 else 0.9,
                }
            )
        if mode == "window":
            rows.reverse()
        with (output / "species_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"jobs": jobs, "datasets": [dataset], "checkpoints": {"baseline": str(checkpoint)}}))
    return manifest


def test_operating_points_gate_negative_scores_and_exclude_empty_predictions(pair):
    points = operating_points(pair)
    assert all(point["n_spectra"] == 4 for point in points)
    assert {
        (point["mode"], point["operating_point"]): (
            point["n_emitted"],
            point["n_retained"],
            point["n_correct"],
            point["precision"],
            point["recall"],
            point["coverage"],
        )
        for point in points
    } == {
        ("ppm", "score_ge_zero"): (4, 3, 1, 1 / 3, 0.25, 0.75),
        ("window", "score_ge_zero"): (3, 2, 2, 1, 0.5, 0.5),
        ("ppm", "all_emitted"): (4, 4, 2, 0.5, 0.5, 1),
        ("window", "all_emitted"): (3, 3, 3, 1, 0.75, 0.75),
    }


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


def test_hdf_pairing_uses_source_backbones_and_ungated_correctness(paired_manifest):
    pair = load_pairs(paired_manifest)[0]
    assert pair.spectrum_ids.tolist() == [10, 11, 12]
    assert pair.backbones.tolist() == ["PEPTLDE", "RNKELNNGRL", "MASS"]
    assert pair.correct.tolist() == [[True, True], [True, True], [False, False]]
    assert pair.emitted.tolist() == [[True, True], [True, True], [False, False]]
    assert pair.metadata["modes"]["ppm"]["correct_negative_score"] == 1


def test_paired_analysis_retains_sources_and_operating_point_definitions(paired_manifest):
    checkpoint = str(paired_manifest.parent / "selected.ckpt")
    (paired_manifest.parent / "checkpoint/final.ckpt").rename(checkpoint)
    for mode in ("ppm", "window"):
        config_path = paired_manifest.parent / mode / "config.yaml"
        config = OmegaConf.load(config_path)
        config.inference.model.checkpoint = checkpoint
        OmegaConf.save(config, config_path)
    report_path = analyze(paired_manifest, paired_manifest.parent / "analysis")
    report = json.loads(report_path.read_text())
    assert report_path.name == "analysis.json"
    assert report["checkpoint"] == checkpoint
    dataset = report["datasets"][0]
    assert dataset["checkpoint"] == checkpoint
    assert dataset["n_spectra"] == 3
    assert dataset["n_backbones"] == 3
    assert dataset["modes"]["ppm"]["predictions"] == str(
        paired_manifest.parent / "ppm/predictions/species_predictions.csv"
    )
    with (report_path.parent / "operating_points.csv").open(newline="") as handle:
        points = list(csv.DictReader(handle))
    assert [(point["operating_point"], int(point["n_correct"])) for point in points] == [
        ("score_ge_zero", 1),
        ("score_ge_zero", 1),
        ("all_emitted", 2),
        ("all_emitted", 2),
    ]
