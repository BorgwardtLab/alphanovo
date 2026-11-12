"""HLA length products retain PSM denominators and unique-backbone recovery."""

import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_2 import make_pxd6939_length_recall


@pytest.fixture
def current_hla2_spectra(prepared_hla_entries):
    frame = pd.DataFrame(
        {
            "rawbase": "run",
            "scan": [1, 2, 3, 4],
            "pep_gt": ["A" * 9] * 3 + ["A" * 26],
            "nAA": [9, 9, 9, 26],
            "emitted": [True, True, False, True],
            "is_correct": [True, False, False, True],
            "aa_target": [9, 9, 9, 26],
            "aa_predicted": [9, 9, 0, 26],
            "aa_matches": [9, 0, 0, 26],
            "mass_valid": [True, True, False, True],
            "valid": [True, True, False, True],
            "score": [0.9, 0.8, float("nan"), 0.7],
        }
    )
    return prepared_hla_entries(frame)


def test_length_panel_recomputes_current_metrics_despite_stale_table(tmp_path, monkeypatch, current_hla2_spectra):
    stale = tmp_path / "eval_AlphaNovo_per_length.csv"
    pd.DataFrame(
        [
            {
                "len_bin": "<=12",
                "peptide_recall": 1.0,
                "peptide_precision": 1.0,
                "n_labeled": 999,
                "metric_endpoint": "ptm_aware_novor",
            }
        ]
    ).to_csv(stale, index=False)
    stale_bytes = stale.read_bytes()
    monkeypatch.setattr(
        make_pxd6939_length_recall.novor, "load_scored_frames", lambda *_args: {"AlphaNovo": current_hla2_spectra}
    )

    counts, recovery, metrics = make_pxd6939_length_recall._load_scored_frames("current_reference", ["AlphaNovo"])

    assert counts.to_dict() == {"<=12": 3, ">=22": 1}
    current = metrics["AlphaNovo"].set_index("len_bin")
    assert current.loc["<=12", "peptide_recall"] == pytest.approx(1 / 3)
    assert current.loc["<=12", "peptide_precision"] == 0.5
    assert recovery.loc["AlphaNovo", "gt_peptides"] == 2
    assert recovery.loc["AlphaNovo", "correctly_assigned_unique_peptides"] == 2
    assert stale.read_bytes() == stale_bytes


def test_length_panel_requires_shared_reference_length_counts(monkeypatch, current_hla2_spectra):
    monkeypatch.setattr(
        make_pxd6939_length_recall.novor,
        "load_scored_frames",
        lambda *_args: {"first": current_hla2_spectra, "second": current_hla2_spectra.iloc[1:]},
    )
    with pytest.raises(ValueError, match="reference PSM length denominators"):
        make_pxd6939_length_recall._load_scored_frames("current_reference", ["first", "second"])
