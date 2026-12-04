import pandas as pd
import pytest

from experiments.entrapment.accepted_report import read_accepted_report

REPORT = pd.DataFrame(
    {
        "Run": ["accepted", "high_pep", "high_global", "short", "missing_pep"],
        "Stripped.Sequence": ["PEPTIDEK", "PEPTIDEK", "PEPTIDEK", "PEPTIDE", "PEPTIDEK"],
        "Q.Value": [0.01] * 5,
        "Global.Q.Value": [0.01, 0.01, 0.02, 0.01, 0.01],
        "PEP": [0.01, 0.02, 0.01, 0.0, None],
    }
)


@pytest.mark.parametrize(
    ("policy", "runs"),
    [
        (
            {"q_value_max": 0.01, "global_q_value_max": None, "pep_value_max": 0.01, "min_peptide_length": 8},
            ["accepted", "high_global"],
        ),
        (
            {"q_value_max": 0.01, "global_q_value_max": 0.01, "pep_value_max": None, "min_peptide_length": None},
            ["accepted", "high_pep", "short", "missing_pep"],
        ),
    ],
)
def test_accepted_report_applies_only_the_set_limits(tmp_path, policy, runs):
    path = tmp_path / "report.parquet"
    REPORT.to_parquet(path)
    assert read_accepted_report(path, policy, ["Run"]).Run.tolist() == runs
