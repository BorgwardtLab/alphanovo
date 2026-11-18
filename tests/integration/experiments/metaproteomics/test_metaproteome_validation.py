"""Held-out recovery preserves the scientific discovery/acquisition split."""

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import metaproteome_validation as validation
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json


@pytest.fixture
def validation_workspace(tmp_path):
    run_root = tmp_path / "native"
    populations, observations, folds = {}, [], {}
    for number, fold in enumerate("ABC"):
        heldout = [f"run{index}" for index in range(number * 4, (number + 1) * 4)]
        folds[fold] = heldout
        retention = pd.DataFrame(
            {
                "candidate_id": [f"{fold}-observed", f"{fold}-unobserved", f"{fold}-excluded"],
                "sequence": ["PEPTIDEK", "ACDKEFKGK", "VCDEFGK"],
                "retained": [True, True, False],
            }
        )
        retention_path = tmp_path / f"retention_{fold}.parquet"
        retention.to_parquet(retention_path, index=False)
        populations[fold] = {"retention": str(retention_path)}
        observations.extend(
            {
                "fold": fold,
                "condition": "baseline" if search == "standard" else "heldout_augmented",
                "search": search,
                "run": heldout[0],
                "normalized_sequence": "PEPTIDEK",
            }
            for search in ("standard", "augmented")
        )
    source = run_root / "reporting/summary/reinjection_observations.parquet"
    source.parent.mkdir(parents=True)
    pd.DataFrame(observations).to_parquet(source, index=False)
    write_json(run_root / "PREPARED.json", {"candidate_populations": populations})
    return run_root, folds


def test_recovery_counts_every_retained_candidate_and_only_expanded_matches(validation_workspace, tmp_path):
    run_root, folds = validation_workspace
    validation.run_reinjection(run_root, tmp_path / "validation")
    per_fold = pd.read_csv(tmp_path / "validation" / "per_fold.csv").set_index("fold")
    assert per_fold.candidates.to_dict() == dict.fromkeys("ABC", 2)
    assert per_fold.recovered.to_dict() == dict.fromkeys("ABC", 1)
    recovery = pd.read_parquet(tmp_path / "validation" / "candidate_recovery.parquet").set_index("candidate_id")
    assert recovery.loc["B-observed", "recovered_runs"].tolist() == [folds["B"][0]]
    assert not recovery.loc["B-unobserved", "recovered"]


@pytest.mark.parametrize(
    ("observed", "search", "recovered"),
    [
        ("GGPEPGGK", "augmented", True),
        ("NPEPGGK", "augmented", True),
        ("NPEPNK", "augmented", False),
        ("NPEPGGK", "standard", False),
    ],
)
def test_recovery_accepts_one_mass_equivalent_replacement(observed, search, recovered):
    candidates = pd.DataFrame({"fold": ["A"], "sequence": ["GGPEPGGK"]})
    observations = pd.DataFrame({"fold": ["A"], "search": [search], "run": ["run1"], "normalized_sequence": [observed]})
    result = validation.candidate_recovery(candidates, observations).iloc[0]
    assert bool(result.recovered) is recovered
    assert list(result.recovered_runs) == (["run1"] if recovered else [])
