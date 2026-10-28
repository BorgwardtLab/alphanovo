from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.analysis import score_predictions
from experiments.benchmark.bootstrap_metrics import bootstrap_group, validate_outputs


@pytest.fixture
def paired_scores() -> dict[str, pd.DataFrame]:
    aligned = pd.DataFrame(
        {
            "dataset": ["benchmark"] * 4,
            "species": ["one", "one", "two", "two"],
            "input_file": "prepared.hdf",
            "input_entry_id": ["a", "b", "c", "d"],
            "source_spectrum_id": ["a", "b", "c", "d"],
            "source_file": "original.raw",
            "backbone_id": ["A", "C", "A", "C"],
            "target_masses": [[71.0], [103.0], [71.0], [103.0]],
            "pred_masses": [[71.0], [], [], [103.0]],
        }
    )
    return {model: score_predictions(aligned, model) for model in ("AlphaNovo", "Casanovo")}


@pytest.mark.parametrize("overlapping_acquisitions", [False, True])
def test_macro_draws_share_repeated_backbones_between_strata(paired_scores, tmp_path: Path, overlapping_acquisitions):
    if overlapping_acquisitions:
        for frame in paired_scores.values():
            frame["source_spectrum_id"] = ["a", "b", "a", "b"]
    prefix = tmp_path / "bootstrap"
    summary = bootstrap_group(paired_scores, prefix, num_replicates=32, seed=7, macro=True)
    recall = summary.loc[summary["metric"].eq("pep_recall")]
    assert recall["point"].eq(0.5).all()
    assert recall["interval_status"].eq("degenerate").all()
    assert summary["n_backbones"].eq(2).all()
    assert summary["n_psms"].eq(4).all()
    assert summary["n_spectra"].eq(2 if overlapping_acquisitions else 4).all()
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
        assert np.all(archive["AlphaNovo__pep_recall"] == 0.5)
        assert np.array_equal(archive["AlphaNovo__pep_recall"], archive["Casanovo__pep_recall"])


def test_macro_does_not_drop_empty_resampled_strata(paired_scores, tmp_path: Path):
    for frame in paired_scores.values():
        frame["backbone_id"] = ["A", "C", "D", "E"]
    prefix = tmp_path / "bootstrap"
    summary = bootstrap_group(paired_scores, prefix, num_replicates=64, seed=7, macro=True)
    assert summary.loc[summary["metric"].eq("pep_recall"), "interval_status"].eq("incomplete_support").all()
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
        assert np.isnan(archive["AlphaNovo__pep_recall"]).any()


def test_pooled_points_weight_spectra_instead_of_strata(paired_scores, tmp_path: Path):
    expanded = {}
    for model, frame in paired_scores.items():
        expanded[model] = pd.concat(
            [frame, frame.iloc[[0]].assign(input_entry_id="extra", source_spectrum_id="extra")], ignore_index=True
        )
    pooled = bootstrap_group(expanded, tmp_path / "pooled/bootstrap", num_replicates=16, seed=8, group_name="regime")
    macro = bootstrap_group(expanded, tmp_path / "macro/bootstrap", num_replicates=16, seed=8, macro=True)
    assert pooled.loc[pooled["metric"].eq("pep_recall"), "point"].eq(3 / 5).all()
    assert np.allclose(macro.loc[macro["metric"].eq("pep_recall"), "point"], (2 / 3 + 1 / 2) / 2)
    assert pooled["species"].eq("regime").all()


def test_paired_bootstrap_rejects_different_spectrum_order(paired_scores, tmp_path: Path):
    paired_scores["Casanovo"] = paired_scores["Casanovo"].iloc[::-1]
    with pytest.raises(ValueError, match="same reference entries"):
        bootstrap_group(paired_scores, tmp_path / "bootstrap", num_replicates=16, seed=8)


def test_bundle_rejects_changed_estimates(paired_scores, tmp_path: Path):
    prefix = tmp_path / "bootstrap"
    summary = bootstrap_group(paired_scores, prefix, num_replicates=16, seed=8)
    summary.loc[0, "point"] = 0.123
    summary.to_csv(prefix.with_suffix(".csv"), index=False)
    with pytest.raises(ValueError, match="disagrees with scored counts"):
        validate_outputs(prefix)
