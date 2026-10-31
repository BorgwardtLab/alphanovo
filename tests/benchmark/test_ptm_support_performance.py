"""Training-support plots require a complete, unambiguous checkpoint census."""

import pandas as pd
import pytest

from experiments.benchmark.ptm_support_performance import _correlation_tests, _join_training_support


@pytest.fixture
def support_inputs(tmp_path):
    performance = pd.DataFrame(
        {"stratum": ["oxidation", "phospho"], "modification": ["Oxidation@M", "Phospho@S"], "value": [0.8, 0.4]}
    )
    census = pd.DataFrame(
        {"stratum": ["phospho", "oxidation"], "training_psms": [10, 20], "training_unique_sequences": [2, 4]}
    )
    return performance, census, tmp_path / "support.csv"


def test_relationship_joins_census_by_modification_and_keeps_descriptive_estimand(support_inputs):
    performance, census, path = support_inputs
    census.to_csv(path, index=False)
    data = _join_training_support(performance, path)
    assert data.stratum.tolist() == ["phospho", "oxidation"]
    assert data.value.tolist() == [0.4, 0.8]
    assert data.training_psms.tolist() == [10, 20]
    statistics = _correlation_tests(data)
    assert statistics.n_modifications.eq(2).all()
    assert statistics.spearman_rho.tolist() == pytest.approx([1, 1])
    assert statistics.inference_status.eq("descriptive_only_overlapping_strata").all()


@pytest.mark.parametrize("case", ["missing", "duplicate", "nonpositive"])
def test_relationship_rejects_incomplete_or_ambiguous_census(support_inputs, case):
    performance, census, path = support_inputs
    if case == "missing":
        census = census.iloc[:1]
    elif case == "duplicate":
        census = pd.concat([census, census.iloc[:1]])
    else:
        census.loc[0, "training_psms"] = 0
    census.to_csv(path, index=False)
    with pytest.raises(ValueError, match="census repeats|each displayed stratum"):
        _join_training_support(performance, path)
