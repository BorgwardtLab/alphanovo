import json

import pandas as pd
import pytest
from cdr_example.select_example import main as select_example
from cdr_example.select_example import validate_example_selection


@pytest.fixture
def direct_hits():
    return pd.DataFrame(
        [
            ("run", "PEPTIDEK2", "PEPTIDEK", 0.001),
            ("run", "ACDEFGHIK2", "ACDEFGHIK", 0.005),
            ("other", "ACDEFGHIK2", "ACDEFGHIK", 0.005),
            ("last", "PEPTIDER2", "PEPTIDER", 0.009),
        ],
        columns=["Run", "Precursor.Id", "Stripped.Sequence", "PEP"],
    )


@pytest.fixture
def example_inputs(tmp_path, direct_hits):
    population = tmp_path / "population"
    evidence = tmp_path / "evidence"
    population.mkdir()
    evidence.mkdir()
    direct_hits.assign(provenance="airr").to_csv(population / "accepted_hits.tsv.gz", sep="\t", index=False)
    (population / "manifest.json").write_text(json.dumps({"acceptance_policy": {"q_value_max": 0.01}}))
    return population, evidence


@pytest.mark.parametrize(
    ("sequence", "pep", "at_median", "interval", "equal"),
    [("PEPTIDEK", 0.001, False, [0, 25], 1), ("ACDEFGHIK", 0.005, True, [25, 75], 2)],
)
def test_selected_hit_uses_all_direct_observations(example_inputs, sequence, pep, at_median, interval, equal):
    population, evidence = example_inputs
    example = {
        "id": "example",
        "dia_run": "run",
        "dia_sequence": sequence,
        "dia_charge": 2,
        "peptide": sequence,
        "dia_pep": pep,
    }
    (evidence / "examples.json").write_text(json.dumps([example]))

    result = validate_example_selection(population, example)
    assert result["selected_pep"] == pep
    assert result["direct_hit_count"] == 4
    assert result["median_pep"] == 0.005
    assert result["at_exact_median"] is at_median
    assert result["equal_pep_hits"] == equal
    assert result["percentile_tie_interval"] == interval

    if not at_median:
        with pytest.raises(ValueError, match="exact accepted-hit median"):
            select_example(evidence, population, evidence / "new_selection")
