import pandas as pd
import pytest

from experiments.benchmark.compositing import render_benchmark


@pytest.fixture
def scored_psms(prepared_hla_entries):
    frame = pd.DataFrame(
        {
            "pep_gt": ["ACDEFGHK", "ACDEFGHK", "MPEPTLDE", "MPEPTLDE", "AAAAAAAAA", "AAAAAAAAAAAAA"],
            "nAA": [8, 8, 8, 8, 9, 13],
            "emitted": [True, True, True, False, True, True],
            "score": [0.9, 0.8, 0.7, float("nan"), 0.6, 0.5],
            "is_correct": [True, True, False, False, False, True],
            "valid": [True, True, True, False, True, True],
            "mass_valid": [True, True, True, False, True, True],
            "aa_matches": [8, 8, 0, 0, 0, 13],
            "aa_target": [8, 8, 8, 8, 9, 13],
            "aa_predicted": [8, 8, 8, 0, 9, 13],
        }
    )
    return prepared_hla_entries(frame.assign(rawbase="run", scan=range(len(frame))))


@pytest.mark.parametrize("kind", ["hla1", "hla2"])
def test_novor_recovery_deduplicates_references_without_dropping_psm_errors(monkeypatch, scored_psms, kind):
    monkeypatch.setattr(render_benchmark.novor, "load_scored_frames", lambda *args: {"model": scored_psms})
    counts, recovery, metrics = render_benchmark._hla_novor_metrics(kind, "unused", ["model"])
    row = recovery.loc["model"]
    assert row["gt_peptides"] == (3 if kind == "hla1" else 4)
    assert row["correctly_assigned_unique_peptides"] == (1 if kind == "hla1" else 2)
    if kind == "hla1":
        length = metrics["model"].set_index("nAA").loc[8]
        assert counts.sum() == 5
        assert length["novor_recall"] == pytest.approx(2 / 4)
        assert length["novor_precision"] == pytest.approx(2 / 3)
    else:
        length = metrics["model"].set_index("len_bin").loc["<=12"]
        assert counts.sum() == 6
        assert counts.index.tolist() == ["<=12", "13-15"]
        assert length["novor_recall"] == pytest.approx(2 / 5)
        assert length["novor_precision"] == pytest.approx(2 / 4)


def test_novor_comparison_rejects_different_reference_populations(monkeypatch, scored_psms):
    other = scored_psms.iloc[2:].copy()
    monkeypatch.setattr(
        render_benchmark.novor, "load_scored_frames", lambda *args: {"first": scored_psms, "second": other}
    )
    with pytest.raises(ValueError, match="denominator"):
        render_benchmark._hla_novor_metrics("hla1", "unused", ["first", "second"])


@pytest.mark.parametrize("kind", ["hla1", "hla2"])
def test_novor_length_precision_retains_no_emission_convention(scored_psms, kind):
    missing = scored_psms.assign(
        emitted=False, mass_valid=False, valid=False, is_correct=False, aa_matches=0, aa_predicted=0
    )
    _, recovery, metrics = render_benchmark._summarize_hla_novor_metrics(kind, {"model": missing})
    populated = metrics["model"].loc[metrics["model"]["n_labeled"].gt(0)]
    assert populated["novor_recall"].tolist() == [0.0] * len(populated)
    assert populated["novor_precision"].tolist() == [1.0] * len(populated)
    assert recovery.loc["model", "reference_backbone_recall"] == 0.0
