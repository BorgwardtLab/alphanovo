import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.ptm_holdout_bootstrap import (
    bootstrap_cell,
    validate_bootstrap_cell,
    write_bootstrap_cell,
)


@pytest.fixture
def write_psms(tmp_path):
    def write(model, correct, emitted, backbones, *, scores=None, strata=None):
        psms_count = len(correct)
        columns = {
            "dataset": "ptm_holdout",
            "species": strata or ["mod_a"] * psms_count,
            "input_file": "prepared.hdf",
            "input_entry_id": [str(index) for index in range(psms_count)],
            "source_file": ["original.raw"] * psms_count,
            "source_spectrum_id": [str(index) for index in range(psms_count)],
            "backbone_id": backbones,
            "is_correct": correct,
            "emitted": emitted,
        }
        if scores is not None:
            columns["score"] = scores
        path = tmp_path / f"{model}_ptm_holdout.csv"
        pd.DataFrame(columns).to_csv(path, index=False)
        return path

    return write


def test_emission_denominator_is_independent_of_missing_or_spurious_confidence(tmp_path, write_psms):
    write_psms(
        "Scored",
        [True, False, False, False],
        [True, True, False, False],
        ["A", "C", "D", "E"],
        scores=[None, 0.5, 0.8, None],
    )
    write_psms("Unscored", [True, False, False, False], [True, True, False, False], ["A", "C", "D", "E"])
    frame = bootstrap_cell(tmp_path, "ptm_holdout", replicates=256, seed=7).set_index("model")
    for model in ("Scored", "Unscored"):
        assert frame.loc[model, "pep_recall"] == 0.25
        assert frame.loc[model, "pep_precision"] == 0.5
    for column in ("pep_recall_lo", "pep_recall_hi"):
        assert frame.loc["Scored", column] == frame.loc["Unscored", column]


def test_bootstrap_preserves_opaque_acquisition_identifiers(tmp_path, write_psms):
    path = write_psms("Scored", [True, False, True], [True] * 3, ["NA", "AC", "DE"])
    frame = pd.read_csv(path, keep_default_na=False)
    frame["source_spectrum_id"] = ["001", "1", "NA"]
    frame.to_csv(path, index=False)
    result = bootstrap_cell(tmp_path, "ptm_holdout", replicates=16, seed=7).iloc[0]
    assert result.n_psms == 3
    assert result.n_spectra == 3
    assert result.n_backbones == 3


@pytest.mark.parametrize("column", ["emitted", "backbone_id"])
def test_missing_authoritative_emission_or_backbone_is_rejected(tmp_path, write_psms, column):
    path = write_psms("Scored", [True, False], [True, True], ["A", "C"], scores=[0.9, 0.1])
    frame = pd.read_csv(path)
    frame.drop(columns=[column]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing authoritative PSM fields"):
        bootstrap_cell(tmp_path, "ptm_holdout", replicates=64, seed=1)


def test_audited_nine_of_twenty_eight_has_nonzero_uncertainty(tmp_path, write_psms):
    backbones = np.array(["A" * (index + 1) for index in range(28)])
    write_psms("Model", np.arange(28) < 9, np.ones(28, dtype=bool), backbones)
    result = bootstrap_cell(tmp_path, "ptm_holdout", 1024, 4).iloc[0]
    assert result["pep_recall"] == pytest.approx(9 / 28)
    assert result["pep_recall_lo"] < 9 / 28 < result["pep_recall_hi"]
    assert result["pep_recall_interval_status"] == "estimable"


@pytest.mark.parametrize(
    ("backbones", "status"), [(["A"] * 7, "insufficient_units"), (["A", "C", "D", "E", "F", "G", "H"], "degenerate")]
)
def test_seven_of_seven_is_not_certainty(tmp_path, write_psms, backbones, status):
    write_psms("Model", np.ones(7, dtype=bool), np.ones(7, dtype=bool), backbones)
    result = bootstrap_cell(tmp_path, "ptm_holdout", 256, 1).iloc[0]
    assert result["pep_recall"] == 1
    for metric in ("pep_recall", "pep_precision"):
        assert np.isnan(result[f"{metric}_lo"])
        assert np.isnan(result[f"{metric}_hi"])
        assert result[f"{metric}_interval_status"] == status


def test_repeated_backbone_concentration_changes_estimand_and_uncertainty(tmp_path, write_psms):
    correct = np.array([True] * 99 + [False])
    backbones = np.array(["A"] * 99 + ["C"])
    write_psms("Model", correct, np.ones(100, dtype=bool), backbones)
    cluster = bootstrap_cell(tmp_path, "ptm_holdout", 1024, 3).iloc[0]
    result_entry = bootstrap_cell(tmp_path, "ptm_holdout", 1024, 3, resampling_unit="entry").iloc[0]
    assert cluster["pep_recall"] == 0.99
    assert cluster["pep_recall_backbone_balanced"] == pytest.approx(0.5)
    assert cluster["n_backbones"] == 2
    assert cluster["pep_recall_lo"] == 0
    assert cluster["pep_recall_hi"] == 1
    assert result_entry["pep_recall_lo"] > 0.9
    assert result_entry["inference_scope"] == "conditional_on_entries"


def test_conflicting_shared_stratum_references_are_rejected(tmp_path, write_psms):
    write_psms("A", [True, False], [True, True], ["A", "C"])
    write_psms("B", [True, False], [True, True], ["A", "D"])
    with pytest.raises(ValueError, match="reference backbone alignment"):
        bootstrap_cell(tmp_path, "ptm_holdout", 16, 1)


def test_unavailable_strata_are_not_imputed_or_dropped_for_other_models(tmp_path, write_psms):
    write_psms(
        "A",
        [True, False, True, True],
        [True] * 4,
        ["A", "C", "D", "E"],
        strata=["mod_a", "mod_a", "mod_b", "mod_b"],
    )
    write_psms("B", [True, False], [True, True], ["A", "C"])

    frame = bootstrap_cell(tmp_path, "ptm_holdout", 256, 1).set_index(["model", "stratum"])

    assert set(frame.index) == {("A", "mod_a"), ("A", "mod_b"), ("B", "mod_a")}
    assert frame.loc[("A", "mod_a"), "pep_recall"] == 0.5
    assert frame.loc[("B", "mod_a"), "pep_recall"] == 0.5
    assert frame.loc[("A", "mod_b"), "pep_recall"] == 1.0
    assert frame["n_psms"].eq(2).all()


def test_correct_without_a_prediction_is_rejected(tmp_path, write_psms):
    write_psms("Model", [True], [False], ["A"])
    with pytest.raises(ValueError, match="marked correct with no prediction"):
        bootstrap_cell(tmp_path, "ptm_holdout", 8, 0)


def test_zero_prediction_precision_has_no_estimable_interval(tmp_path, write_psms):
    write_psms("Model", [False, False], [False, False], ["A", "C"])
    result = bootstrap_cell(tmp_path, "ptm_holdout", 32, 3).iloc[0]
    assert result["pep_precision"] == 1.0
    assert result["pep_precision_backbone_balanced"] == 1.0
    assert result["pep_precision_interval_status"] == "undefined_point"
    assert np.isnan(result["pep_precision_lo"])
    assert np.isnan(result["pep_precision_hi"])


def test_saved_bootstrap_uses_points_without_producer_sidecars(tmp_path, write_psms):
    write_psms("Model", [True, False, True], [True] * 3, ["A", "C", "D"])
    saved = tmp_path / "intervals.parquet"
    frame = write_bootstrap_cell(saved, tmp_path, "ptm_holdout", 32, 7)
    assert frame.loc[0, "pep_recall"] == pytest.approx(2 / 3)
    assert not saved.with_suffix(".json").exists()
    pd.testing.assert_frame_equal(validate_bootstrap_cell(saved), frame)


@pytest.mark.parametrize(("field", "value"), [("pep_recall", np.inf), ("pep_recall", 1.2), ("pep_recall_hi", -1.0)])
def test_saved_bootstrap_rejects_invalid_statistical_values(tmp_path, write_psms, field, value):
    write_psms("Model", [True, False, True], [True] * 3, ["A", "C", "D"])
    saved = tmp_path / "intervals.parquet"
    frame = write_bootstrap_cell(saved, tmp_path, "ptm_holdout", 32, 7)
    frame.loc[0, field] = value
    frame.to_parquet(saved, index=False)
    with pytest.raises(ValueError, match="outside|bounds"):
        validate_bootstrap_cell(saved)
