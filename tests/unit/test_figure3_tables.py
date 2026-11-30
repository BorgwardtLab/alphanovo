"""Population, matching and within-condition summaries of the Figure 3 panel g to j tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from experiments.trustability.mpnst_inputs import (
    accepted_exemplar,
    library_retention_times,
    load_report,
    predicted_grids,
)
from experiments.trustability.panel_g_sequence_coverage import coverage_table
from experiments.trustability.panel_hj_rt_cv import cv_table, retention_time_table
from experiments.trustability.panel_i_fragment_agreement import fragment_agreement_table
from experiments.trustability.tables import require_coverage


@pytest.fixture(scope="module")
def settings():
    with initialize_config_dir(
        version_base="1.3", config_dir=str(Path(__file__).parents[2] / "experiments/trustability")
    ):
        figures = compose("figures")
    return OmegaConf.to_container(figures.mpnst.settings, resolve=True)


@pytest.fixture
def report_paths(tmp_path):
    rows = []
    for sequence, pep in (
        ("ALLPEPTIDE", 0.001),
        ("AILPEPTIDE", 0.002),
        ("GGGGGGGGG", 0.001),
        ("WWWWWWWWW", 0.001),
        ("ALLPEPTIDE", 0.01),
        ("AILPEPTIDE", 0.02),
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


def test_report_uses_matrix_population_and_inclusive_pep_without_qvalue_cut(report_paths, settings):
    table = load_report(*report_paths, settings)
    assert table.sequence.tolist() == ["ALLPEPTIDE", "AILPEPTIDE", "ALLPEPTIDE"]
    assert table.peptide.tolist() == ["AIIPEPTIDE"] * 3
    assert table.side.tolist() == ["appended"] * 3
    assert table.origin.tolist() == ["folded"] * 3
    assert table.well.tolist() == ["C7"] * 3
    assert table["Q.Value"].eq(0.5).all()


def test_report_rejects_unknown_conditions(report_paths, settings):
    report, detections = report_paths
    pd.read_parquet(report).assign(Run="example_HumanP1_1_A1").to_parquet(report)
    with pytest.raises(ValueError, match="runs outside the MPNST wells"):
        load_report(report, detections, settings)


@pytest.fixture
def injections():
    return pd.DataFrame(
        {
            "Run": ["run1", "run2", "run3"],
            "well": "C7",
            "line": "90-8TL",
            "side": "canonical",
            "Modified.Sequence": ["ALM(UniMod:35)AA", "AIM(UniMod:35)AA", "ALM(UniMod:35)AA"],
            "Precursor.Charge": 2,
            "Precursor.Normalised": [10.0, 20.0, 30.0],
            "PEP": 0.001,
        }
    )


def test_cv_uses_lowest_pep_per_il_equivalent_precursor_and_run(injections, settings):
    duplicate = injections.iloc[[0]].assign(
        **{"Modified.Sequence": "AIM(UniMod:35)AA", "Precursor.Normalised": 1000.0, "PEP": 0.01}
    )
    result = cv_table(pd.concat([duplicate, injections], ignore_index=True), settings["min_replicates_for_cv"])
    assert len(result) == 1
    assert result.n_injections.item() == 3
    assert result.mean_quantity.item() == 20
    assert result.cv_pct.item() == pytest.approx(100 * np.std([10, 20, 30], ddof=1) / 20)
    assert cv_table(pd.concat([injections.iloc[:2]] * 2, ignore_index=True), settings["min_replicates_for_cv"]).empty
    unquantified = injections.assign(**{"Precursor.Normalised": [0.0, 20.0, 30.0]})
    assert cv_table(unquantified, settings["min_replicates_for_cv"]).empty
    quantified_spelling = injections.iloc[[0]].assign(**{"Modified.Sequence": "AIM(UniMod:35)AA", "PEP": 0.01})
    unquantified_best = pd.concat([quantified_spelling, unquantified], ignore_index=True)
    assert cv_table(unquantified_best, settings["min_replicates_for_cv"]).empty


@pytest.mark.parametrize(
    "changes",
    [
        {"Modified.Sequence": "ALMAA"},
        {"Precursor.Charge": 3},
        {"well": "C8", "line": "90-8TL +IFN", "Run": ["ifn1", "ifn2", "ifn3"]},
    ],
)
def test_cv_keeps_modifications_charges_and_conditions_separate(injections, changes, settings):
    other = injections.assign(**changes, **{"Precursor.Normalised": [40, 50, 60]})
    result = cv_table(pd.concat([injections, other], ignore_index=True), settings["min_replicates_for_cv"])
    assert sorted(result.mean_quantity) == [20, 50]
    assert result.n_injections.tolist() == [3, 3]


def test_report_loader_retains_modified_sequence_for_cv(injections, settings, tmp_path):
    report = injections.assign(
        Run=[f"example_HumanP1_{i}_C7" for i in range(3)],
        **{"Stripped.Sequence": "ALMAAAAAA", "Modified.Sequence": "ALM(UniMod:35)AAAAAA", "Q.Value": 0.001, "RT": 10},
    )
    report.to_parquet(tmp_path / "report.parquet")
    pd.DataFrame({"peptide": ["AIMAAAAAA"], "population": ["Canonical"], "origin": ["uniprot"]}).to_csv(
        tmp_path / "detections.csv", index=False
    )
    frame = load_report(tmp_path / "report.parquet", tmp_path / "detections.csv", settings)
    result = cv_table(frame, settings["min_replicates_for_cv"])
    assert result.precursor.tolist() == ["AIM(UNIMOD:35)AAAAAA"]
    assert result.cv_pct.item() == 50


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


def test_fragment_agreement_scores_every_precursor_with_unobserved_library_fragments_as_zero(selected_precursors):
    observed = pd.DataFrame(
        {
            "sequence": ["PEPTIDE"] * 4 + ["AAAAAAA"] * 2,
            "precursor_charge": [2] * 4 + [1] * 2,
            "kind": ["b", "b", "y", "y", "b", "b"],
            "fragment_charge": 1,
            "number": [1, 2, 1, 2, 1, 2],
            "measured": [1, 2, 3, 4, 1, 2],
        }
    )
    predicted = pd.DataFrame(
        {
            "sequence": ["PEPTIDE"] * 4 + ["AAAAAAA"] * 3,
            "precursor_charge": [2] * 4 + [1] * 3,
            "series": ["b", "b", "y", "y", "b", "b", "b"],
            "fragment_charge": 1,
            "number": [1, 2, 1, 2, 1, 2, 3],
            "predicted": [2, 4, 6, 8, 1, 2, 3],
        }
    )
    table = fragment_agreement_table(selected_precursors, observed, predicted).set_index("sequence")
    assert table.loc["PEPTIDE", "pearson"] == pytest.approx(1)
    assert table.loc["AAAAAAA", "pearson"] == pytest.approx(pd.Series([1, 2, 0]).corr(pd.Series([1, 2, 3])))
    assert table.n_library.to_dict() == {"PEPTIDE": 4, "AAAAAAA": 3}
    assert table.n_with_signal.to_dict() == {"PEPTIDE": 4, "AAAAAAA": 2}
    duplicate = pd.concat([observed, observed.iloc[[0]]], ignore_index=True)
    with pytest.raises(pd.errors.MergeError):
        fragment_agreement_table(selected_precursors, duplicate, predicted)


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
    library = tmp_path / "speclib.tsv"
    pd.DataFrame({"StrippedPeptide": ["ALLPEPTIDE", "AILPEPTIDE"], "PrecursorCharge": 2, "RT": [0.8, 0.4]}).to_csv(
        library, sep="\t", index=False
    )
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


def test_the_example_precursor_is_the_first_candidate_the_population_accepts():
    accepted = pd.DataFrame({"Run": ["r1", "r2"], "sequence": ["AILPEPTIDE", "GGGGGGGGG"], "charge": [2, 2]})
    candidates = [
        {"sequence": "ALLPEPTIDE", "charge": 2, "source": "first"},
        {"sequence": "AILPEPTIDE", "charge": 2, "source": "second"},
    ]
    assert accepted_exemplar(accepted, candidates).Run == "r1"
    assert accepted_exemplar(accepted, [{"sequence": "GGGGGGGGG", "charge": 2}, *candidates]).Run == "r2"
    with pytest.raises(ValueError, match="none of the configured examples"):
        accepted_exemplar(accepted, [{"sequence": "AILPEPTIDE", "charge": 3}])


def test_library_readers_take_retention_times_and_unmodified_b_y_fragments(tmp_path):
    rows = pd.DataFrame(
        {
            "ModifiedPeptide": ["_ALLPEPTIDE_"] * 3,
            "PrecursorCharge": 2,
            "RT": 0.4,
            "StrippedPeptide": ["ALLPEPTIDE"] * 3,
            "FragmentType": ["b", "y", "y"],
            "RelativeIntensity": [0.5, 1.0, 0.2],
            "FragmentCharge": 1,
            "FragmentNumber": [3, 4, 5],
            "FragmentLossType": ["noloss", "noloss", "H2O"],
        }
    )
    library = tmp_path / "speclib.tsv"
    rows.to_csv(library, sep="\t", index=False)
    retention = library_retention_times(library, {"ALLPEPTIDE"})
    assert retention.to_dict("records") == [{"sequence": "ALLPEPTIDE", "charge": 2, "library_rt": 0.4}]
    grid = predicted_grids(library, {"ALLPEPTIDE"})
    assert grid.series.tolist() == ["b", "y"]
    assert grid.predicted.tolist() == [0.5, 1.0]
