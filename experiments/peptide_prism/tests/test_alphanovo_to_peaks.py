import numpy as np
import pandas as pd
import pytest
from alphanovo_to_peaks import alc_from_score, fit_anchors, to_peaks_frame


def test_fit_anchors_uses_percentiles() -> None:
    s = pd.Series(range(101)) / 100.0
    lo, hi = fit_anchors(s, p_lo=0.5, p_hi=99.5)
    assert lo < hi
    assert 0.0 <= lo < 0.1
    assert 0.9 < hi <= 1.0


def test_alc_from_score_is_integer_0_100_and_monotonic() -> None:
    s = pd.Series([-2.0, 0.0, 0.5, 1.0, 2.0])
    alc = alc_from_score(s, lo=0.0, hi=1.0)
    assert alc.dtype.kind == "i"
    assert alc.tolist() == [0, 0, 50, 100, 100]
    assert alc.is_monotonic_increasing


def test_to_peaks_frame_emits_prism_columns_and_filters_length() -> None:
    av = pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["AAA", "PEPTIDEK", "S" * 30],
            "score": [0.9, 0.9, 0.9],
            "spec_idx": [1, 2, 3],
        }
    )
    out = to_peaks_frame(av, source_file="runA", lo=0.0, hi=1.0, min_len=8, max_len=15)
    assert {"Peptide", "ALC (%)", "Scan", "Fraction"} <= set(out.columns)
    assert out["Peptide"].tolist() == ["PEPTIDEK"]
    assert int(out.iloc[0]["ALC (%)"]) == 90
    assert out.iloc[0]["Scan"] == "runA:2"
    assert (out["Fraction"] == "runA").all()


def test_to_peaks_frame_length_boundaries_inclusive() -> None:
    av = pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["A" * 7, "A" * 8, "A" * 15, "A" * 16],
            "score": [0.5, 0.5, 0.5, 0.5],
            "spec_idx": [1, 2, 3, 4],
        }
    )
    out = to_peaks_frame(av, source_file="r", lo=0.0, hi=1.0, min_len=8, max_len=15)
    assert out["Peptide"].str.len().tolist() == [8, 15]  # 7 and 16 excluded; 8 and 15 kept


def test_to_peaks_frame_groups_candidates_of_one_spectrum() -> None:
    av = pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "PEPTLDEK"],
            "score": [0.9, 0.8],
            "spec_idx": [7, 7],
        }
    )
    out = to_peaks_frame(av, source_file="runX", lo=0.0, hi=1.0, min_len=8, max_len=15)
    assert out["Scan"].tolist() == ["runX:7", "runX:7"]  # both candidates of one spectrum share Scan
    assert (out["Fraction"] == "runX").all()


def test_calibration_rejects_non_finite_scores() -> None:
    s = pd.Series([0.1, np.nan, 0.5])
    with pytest.raises(ValueError, match="non-finite"):
        fit_anchors(s)
    with pytest.raises(ValueError, match="non-finite"):
        alc_from_score(s, lo=0.0, hi=1.0)
