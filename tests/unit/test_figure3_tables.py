"""Numerical population, matching and within-condition Figure 3 summaries."""

import pandas as pd
import pytest

from experiments.trustability.mpnst_inputs import load_report
from experiments.trustability.panel_g_sequence_coverage import coverage_table
from experiments.trustability.panel_hj_rt_cv import cv_table, retention_time_table
from experiments.trustability.panel_i_fragment_agreement import fragment_agreement_table
from experiments.trustability.tables import require_coverage


@pytest.fixture
def report_paths(tmp_path):
    rows = []
    for sequence, pep in (
        ("ALLPEPTIDE", 0.001),
        ("AILPEPTIDE", 0.002),
        ("GGGGGGGGG", 0.001),
        ("WWWWWWWWW", 0.001),
        ("ALLPEPTIDE", 0.01),
        ("SHORT", 0.001),
    ):
        rows.append(
            {
                "Run": "example_HumanP1_1_C7",
                "Stripped.Sequence": sequence,
                "Modified.Sequence": sequence,
                "Precursor.Charge": 2,
                "Q.Value": 0.5,
                "PEP": pep,
                "RT": 10.0,
                "Precursor.Normalised": 100.0,
            }
        )
    report = tmp_path / "report.parquet"
    pd.DataFrame(rows).to_parquet(report)
    detections = tmp_path / "detections.csv"
    pd.DataFrame(
        {
            "peptide": ["AIIPEPTIDE", "GGGGGGGGG", "SHORT"],
            "population": ["Noncanonical", "Source match", "Canonical"],
            "origin": ["folded", "source", "canonical"],
        }
    ).to_csv(detections, index=False)
    return report, detections


def test_report_uses_matrix_population_and_strict_pep_without_qvalue_cut(report_paths):
    table = load_report(*report_paths, max_pep=0.01, min_length=9)
    assert table.sequence.tolist() == ["ALLPEPTIDE", "AILPEPTIDE"]
    assert table.peptide.tolist() == ["AIIPEPTIDE", "AIIPEPTIDE"]
    assert table.side.tolist() == ["appended", "appended"]
    assert table.origin.tolist() == ["folded", "folded"]
    assert table.well.tolist() == ["C7", "C7"]
    assert table["Q.Value"].eq(0.5).all()


def test_report_rejects_unknown_conditions(report_paths):
    report, detections = report_paths
    rows = pd.read_parquet(report).assign(Run="example_HumanP1_1_A1")
    rows.to_parquet(report)
    with pytest.raises(ValueError, match="runs outside the MPNST wells"):
        load_report(report, detections, max_pep=0.01, min_length=9)


@pytest.fixture
def quantified_rows():
    rows = []
    for well, charge, modified, values in (
        ("C7", 1, "ALLPEPTIDE", [100, 200, 300]),
        ("C7", 2, "ALLPEPTIDE", [50, 100, 150]),
        ("C8", 1, "ALLPEPTIDE", [100, 100, 100]),
        ("C7", 1, "AL(UniMod:4)LPEPTIDE", [100, 100, 100]),
        ("C7", 1, "SHORTGROUP", [100, 200]),
        ("C7", 1, "ZEROPEPTIDE", [0, 100, 200]),
    ):
        for index, value in enumerate(values):
            rows.append(
                {
                    "well": well,
                    "line": "cell" if well == "C7" else "cell +IFN",
                    "side": "appended",
                    "Modified.Sequence": modified,
                    "Precursor.Charge": charge,
                    "Precursor.Normalised": value,
                    "PEP": 0.001,
                    "Run": f"{well}_{index}",
                }
            )
    rows.append({**rows[0], "Modified.Sequence": "AILPEPTIDE", "Precursor.Normalised": 900, "PEP": 0.002})
    zero = next(row for row in rows if row["Modified.Sequence"] == "ZEROPEPTIDE")
    rows.append({**zero, "Precursor.Normalised": 200, "PEP": 0.002})
    return pd.DataFrame(rows)


def test_cv_collapses_il_within_run_and_separates_modification_charge_and_condition(quantified_rows):
    result = cv_table(quantified_rows, min_runs=3).set_index(["well", "modified_peptide", "charge"])
    assert len(result) == 4
    assert result.n_injections.eq(3).all()
    assert result.loc[("C7", "AIIPEPTIDE", 1), "cv_pct"] == pytest.approx(50)
    assert result.loc[("C7", "AIIPEPTIDE", 2), "cv_pct"] == pytest.approx(50)
    assert result.loc[("C8", "AIIPEPTIDE", 1), "cv_pct"] == pytest.approx(0)
    assert result.loc[("C7", "AI(UniMod:4)IPEPTIDE", 1), "cv_pct"] == pytest.approx(0)
    assert "ZEROPEPTIDE" not in result.index.get_level_values("modified_peptide")
    assert "SHORTGROUP" not in result.index.get_level_values("modified_peptide")


@pytest.fixture
def selected_precursors():
    return pd.DataFrame(
        {
            "peptide": ["PEPTIDE", "AAAAAAA"],
            "sequence": ["PEPTIDE", "AAAAAAA"],
            "charge": [2, 1],
            "side": ["appended", "canonical"],
            "origin": ["folded", "canonical"],
            "Run": ["r1", "r2"],
            "PEP": [0.001, 0.002],
        }
    )


def test_coverage_counts_b_and_complementary_y_as_one_bond(selected_precursors):
    observed = pd.DataFrame(
        {
            "sequence": ["PEPTIDE"] * 5,
            "precursor_charge": 2,
            "kind": ["b", "y", "b", "b", "z"],
            "number": [1, 6, 3, 7, 5],
        }
    )
    result = coverage_table(selected_precursors, observed).set_index("sequence")
    assert result.loc["PEPTIDE", "covered_bonds"] == 2
    assert result.loc["PEPTIDE", "coverage"] == pytest.approx(2 / 6)
    assert result.loc["AAAAAAA", "covered_bonds"] == 0
    assert result.loc["AAAAAAA", "n_bonds"] == 6
    assert result.loc["AAAAAAA", "coverage"] == 0


def test_fragment_agreement_joins_exact_ion_and_records_threshold_exclusions(selected_precursors):
    observed = pd.DataFrame(
        {
            "sequence": ["PEPTIDE"] * 4 + ["AAAAAAA"] * 3,
            "precursor_charge": [2] * 4 + [1] * 3,
            "kind": ["b", "b", "y", "y", "b", "b", "b"],
            "fragment_charge": 1,
            "number": [1, 2, 1, 2, 1, 2, 3],
            "measured": [1, 2, 3, 4, 1, 2, 3],
        }
    )
    predicted = observed.rename(columns={"kind": "series", "measured": "predicted"})
    predicted["predicted"] *= 2
    accepted, excluded = fragment_agreement_table(selected_precursors, observed, predicted, min_shared=4)
    assert accepted.sequence.tolist() == ["PEPTIDE"]
    assert accepted.pearson.iloc[0] == pytest.approx(1)
    assert accepted.n_shared.tolist() == [4]
    assert excluded.sequence.tolist() == ["AAAAAAA"]
    assert excluded.n_shared.tolist() == [3]
    duplicate = pd.concat([predicted, predicted.iloc[[0]]], ignore_index=True)
    with pytest.raises(pd.errors.MergeError):
        fragment_agreement_table(selected_precursors, observed, duplicate, min_shared=4)


def test_rt_uses_exact_best_pep_spelling_and_median_observed_rt(tmp_path):
    report = pd.DataFrame(
        {
            "peptide": ["AIIPEPTIDE"] * 3,
            "sequence": ["ALLPEPTIDE", "AILPEPTIDE", "ALLPEPTIDE"],
            "side": "appended",
            "Precursor.Charge": 2,
            "RT": [7, 10, 15],
            "PEP": [0.002, 0.001, 0.003],
            "Run": ["r1", "r2", "r3"],
        }
    )
    library = tmp_path / "library.parquet"
    pd.DataFrame(
        {"Stripped.Sequence": ["ALLPEPTIDE", "AILPEPTIDE"], "Precursor.Charge": 2, "RT": [0.8, 0.4]}
    ).to_parquet(library)
    result = retention_time_table(report, library)
    assert result.sequence.tolist() == ["AILPEPTIDE"]
    assert result.library_rt.iloc[0] == 0.4
    assert result.rt.iloc[0] == 10
    assert result.n_runs.iloc[0] == 3


def test_missing_evidence_reports_exact_run_and_spelling(tmp_path):
    required = pd.DataFrame({"Run": ["r1", "r2"], "sequence": ["ALLPEPTIDE", "AILPEPTIDE"], "charge": [1, 2]})
    available = required.assign(sequence="ALLPEPTIDE")
    output = tmp_path / "missing.csv"
    with pytest.raises(ValueError, match="Missing evidence for 1 of 2 selections"):
        require_coverage(required, available, ["Run", "sequence", "charge"], output)
    pd.testing.assert_frame_equal(pd.read_csv(output), required.iloc[[1]].reset_index(drop=True))
    require_coverage(required, required, ["Run", "sequence", "charge"], output)
    assert pd.read_csv(output).empty
