from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.figures.config import load_config
from experiments.trustability.mpnst_inputs import load_report
from experiments.trustability.panel_hj_rt_cv import cv_table


@pytest.fixture(scope="module")
def settings():
    return load_config(Path(__file__).parents[2] / "experiments/trustability/figures.yaml")["mpnst"]["settings"]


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
