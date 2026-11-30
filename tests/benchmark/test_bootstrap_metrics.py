import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.bootstrap import multinomial_weights
from experiments.benchmark.analysis import score_predictions
from experiments.benchmark.bootstrap_metrics import (
    COUNT_COLUMNS,
    RACE_METRICS,
    _cluster_layout,
    _draw_replicates,
    _reduce,
    bootstrap_group,
    validate_outputs,
)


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


@pytest.fixture
def resampling_parts():
    references = [(["A", "A", "C"], [2, 2, 3]), (["A", "D"], [2, 4]), (["E"], [5])]
    matches = [([1, 0, 0], [2, 1, 0], [2, 1, 0]), ([0, 1], [3, 4], [1, 4]), ([0], [0], [0])]
    parts = {"AlphaNovo": [], "Casanovo": []}
    for (backbones, targets), (peptides, predictions, residues) in zip(references, matches, strict=True):
        for model, sources in parts.items():
            predicted = np.asarray(predictions) if model == "AlphaNovo" else np.zeros(len(targets), dtype=int)
            sources.append(
                {
                    "backbone_id": np.asarray(backbones),
                    "aa_target": np.asarray(targets),
                    "pep_match": np.asarray(peptides) if model == "AlphaNovo" else np.zeros(len(targets), dtype=int),
                    "pred_nonempty": predicted > 0,
                    "aa_predicted": predicted,
                    "aa_matches": np.asarray(residues) if model == "AlphaNovo" else np.zeros(len(targets), dtype=int),
                }
            )
    return parts


def _scalar_draws(parts, *, num_replicates, seed, resampling_unit, macro):
    references = next(iter(parts.values()))
    backbones = np.concatenate([part["backbone_id"] for part in references])
    membership, _, units = _cluster_layout(backbones, resampling_unit)
    offsets = np.cumsum([len(part["backbone_id"]) for part in references])[:-1]
    memberships = np.split(membership, offsets)
    if not macro:
        parts = {
            model: [{name: np.concatenate([source[name] for source in sources]) for name in COUNT_COLUMNS}]
            for model, sources in parts.items()
        }
        memberships = [membership]
    samples = {f"{model}__{metric}": [] for model in parts for metric in RACE_METRICS}
    for chunk in multinomial_weights(units, num_replicates, np.random.default_rng(seed)):
        for weights in chunk:
            for model, sources in parts.items():
                reductions = []
                for source, indices in zip(sources, memberships, strict=True):
                    selected = weights[indices]
                    values = _reduce(source, selected) if selected.sum() else dict.fromkeys(RACE_METRICS, np.nan)
                    if not np.dot(selected, source["pred_nonempty"]):
                        values["pep_precision"] = values["aa_precision"] = np.nan
                    reductions.append(values)
                for metric in RACE_METRICS:
                    samples[f"{model}__{metric}"].append(np.mean([value[metric] for value in reductions]))
    return {key: np.asarray(values) for key, values in samples.items()}


@pytest.mark.parametrize("resampling_unit", ["backbone", "entry"])
@pytest.mark.parametrize("macro", [False, True])
@pytest.mark.parametrize("count_dtype", [np.int64, np.float64])
def test_batched_draws_match_scalar_definition(resampling_parts, resampling_unit, macro, count_dtype):
    for sources in resampling_parts.values():
        for source in sources:
            for name in COUNT_COLUMNS:
                source[name] = source[name].astype(count_dtype)
    settings = {
        "num_replicates": 11,
        "seed": 7,
        "resampling_unit": resampling_unit,
        "macro": macro,
    }
    actual = _draw_replicates(resampling_parts, **settings)
    expected = _scalar_draws(resampling_parts, **settings)
    assert list(actual) == list(expected)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    if macro:
        assert np.isnan(actual["AlphaNovo__pep_recall"]).any()
    else:
        assert np.isnan(actual["Casanovo__pep_precision"]).all()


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


def test_relocated_bundle_reads_its_own_counts(paired_scores, tmp_path: Path):
    prefix = tmp_path / "original/bootstrap"
    expected = bootstrap_group(paired_scores, prefix, num_replicates=16, seed=8)
    relocated = tmp_path / "copied"
    prefix.parent.rename(relocated)
    pd.testing.assert_frame_equal(validate_outputs(relocated / "bootstrap"), expected)

    descriptor = relocated / "bootstrap.json"
    metadata = json.loads(descriptor.read_text())
    member = next(iter(metadata["caches"].values()))["members"][0]
    member["cache_path"] = str(relocated / member["cache_path"])
    descriptor.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="must be relative to its bundle"):
        validate_outputs(relocated / "bootstrap")


def test_bundle_rejects_changed_estimates(paired_scores, tmp_path: Path):
    prefix = tmp_path / "bootstrap"
    summary = bootstrap_group(paired_scores, prefix, num_replicates=16, seed=8)
    summary.loc[0, "point"] = 0.123
    summary.to_csv(prefix.with_suffix(".csv"), index=False)
    with pytest.raises(ValueError, match="disagrees with scored counts"):
        validate_outputs(prefix)


@pytest.mark.parametrize("emissions", [0, 1])
def test_sparse_emissions_leave_precision_replicates_undefined(paired_scores, tmp_path, emissions):
    frame = paired_scores["AlphaNovo"].iloc[:2].copy()
    frame["emitted"] = [bool(emissions), False]
    frame["is_correct"] = False
    frame["pep_match"] = 0
    frame["pred_nonempty"] = [emissions, 0]
    frame["aa_predicted"] = [emissions, 0]
    frame["aa_matches"] = 0
    prefix = tmp_path / "sparse"
    summary = bootstrap_group({"AlphaNovo": frame}, prefix, num_replicates=64, seed=7)
    precision = summary.loc[summary.metric.isin(["pep_precision", "aa_precision"])]
    assert precision.interval_status.eq("incomplete_support").all()
    assert precision.ci_low.isna().all()
    assert precision.ci_high.isna().all()
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as samples:
        for metric in ("pep_precision", "aa_precision"):
            values = samples[f"AlphaNovo__{metric}"]
            assert np.isnan(values).any()
            assert np.all(values[np.isfinite(values)] == 0)
            assert np.isfinite(values).any() == bool(emissions)
        np.testing.assert_array_equal(samples["AlphaNovo__pep_recall"], np.zeros(64))


def test_two_backbone_intervals_follow_binomial_counts(paired_scores, tmp_path):
    frame = paired_scores["AlphaNovo"].iloc[:2].copy()
    frame["pred_nonempty"] = 1
    frame["emitted"] = True
    frame["aa_predicted"] = 1
    summary = bootstrap_group({"AlphaNovo": frame}, tmp_path / "two_backbones", num_replicates=64, seed=7)
    # Two equally likely backbones give count ratios 0, 1/2, and 1 with probabilities 1/4, 1/2, and 1/4.
    assert summary.point.eq(0.5).all()
    assert summary.ci_low.eq(0).all()
    assert summary.ci_high.eq(1).all()
    assert summary.interval_status.eq("estimable").all()
