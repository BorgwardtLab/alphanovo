"""Discovery/test exclusion and observation-owned candidate decisions."""

import copy

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import reinjection_crossfit as workflow


@pytest.fixture
def split():
    runs = [{"run": f"technical_{number}", "injection": number} for number in range(1, 13)]
    folds = {
        fold: {
            "heldout": [row["run"] for row in runs if row["injection"] in numbers],
            "discovery": [row["run"] for row in runs if row["injection"] not in numbers],
        }
        for fold, numbers in workflow.FOLDS.items()
    }
    return runs, folds


def test_numbered_folds_exclude_heldout_even_with_lexicographic_input(split):
    runs, folds = split
    workflow.validate_folds(sorted(runs, key=lambda row: row["run"]), folds)
    assert folds["A"]["heldout"] == ["technical_1", "technical_4", "technical_7", "technical_10"]
    leaked = copy.deepcopy(folds)
    leaked["A"]["discovery"][0] = "technical_1"
    with pytest.raises(ValueError, match="leakage"):
        workflow.validate_folds(runs, leaked)
    wrong_number = copy.deepcopy(folds)
    wrong_number["A"], wrong_number["B"] = wrong_number["B"], wrong_number["A"]
    with pytest.raises(ValueError, match="numbered fold"):
        workflow.validate_folds(runs, wrong_number)


@pytest.fixture
def owned_observations():
    return pd.DataFrame(
        {
            "observation_id": ["A:r2:1", "A:r3:8", "A:r2:2"],
            "fold": ["A"] * 3,
            "run": ["r2", "r3", "r2"],
            "candidate_id": ["c1", "c1", "c2"],
            "normalized_sequence": ["PEPTLDEAA", "PEPTLDEAA", "OTHERSEQAA"],
        }
    )


@pytest.mark.parametrize("conflict", ["complete_hit", "incomplete", "invalid"])
def test_reference_conflicts_and_incompleteness_never_become_absence(owned_observations, conflict):
    statuses = owned_observations.drop(columns="normalized_sequence").assign(
        status=["complete_no_hit", conflict, "complete_no_hit"]
    )
    candidates = workflow.retain_candidates(owned_observations, statuses).set_index("candidate_id")
    assert not candidates.loc["c1", "retained"]
    assert candidates.loc["c1", "status_set"] == ",".join(sorted({"complete_no_hit", conflict}))
    assert candidates.loc["c2", "retained"]
    assert candidates.loc["c1", "observation_count"] == 2


@pytest.mark.parametrize(("column", "replacement"), [("fold", "B"), ("run", "heldout"), ("candidate_id", "c2")])
def test_screen_cannot_borrow_other_observation_ownership(owned_observations, column, replacement):
    statuses = owned_observations.drop(columns="normalized_sequence").assign(status="complete_no_hit")
    statuses.loc[0, column] = replacement
    with pytest.raises(ValueError, match="ownership"):
        workflow.retain_candidates(owned_observations, statuses)


def test_missing_screen_rows_cannot_publish_negative(owned_observations):
    statuses = owned_observations.drop(columns="normalized_sequence").assign(status="complete_no_hit").iloc[:2]
    with pytest.raises(ValueError, match="cover exact"):
        workflow.retain_candidates(owned_observations, statuses)


def test_candidate_identity_cannot_merge_mass_only_alternatives(owned_observations):
    observations = owned_observations.copy()
    observations.loc[1, "normalized_sequence"] = "PEPTLDEAGG"
    statuses = observations.drop(columns="normalized_sequence").assign(status="complete_no_hit")
    with pytest.raises(ValueError, match="distinct scientific sequences"):
        workflow.retain_candidates(observations, statuses)


def test_extraction_retains_duplicate_observations_and_literal_forms(tmp_path):
    path = tmp_path / "predictions.csv"
    sequences = ["PEPTIDEAA", "PEPTLDEAA", "PEPTIDEAA", "PEPTIDEAA", "PEPTIDEAA"]
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": sequences,
            "peptide_prediction_detokenized": sequences,
            "sequence_with_bags": ["PEPTIDEAA", "PEPTLDEAA", "PEPTIDEAA", "PEPTIDEAA", "PEP[TIDE]AA"],
            "score": [0.99, 0.99, 0.99, 0.899, 0.99],
            "spec_idx": [2, 3, 4, 5, 6],
            "beam_rank": [0, 0, 1, 0, 0],
            "prec_mz": [500.0] * 5,
            "prec_charge": [2] * 5,
        }
    ).to_csv(path, index=False)
    row = {"prediction": workflow.identity(path), "run": "discovery", "mzml": {"path": "/input/discovery.mzML"}}
    observations = workflow.extract_observations(row, "A", tmp_path / "eligible.csv")
    assert observations["prediction_row"].tolist() == [0, 1, 2]
    assert observations["sequence"].tolist() == sequences[:3]
    assert len(observations["candidate_id"].unique()) == 1
    assert observations["observation_id"].tolist() == ["A:discovery:0", "A:discovery:1", "A:discovery:2"]


@pytest.mark.parametrize("drift", ["selection", "workflow", "acceptance"])
def test_frozen_inputs_reject_numerical_scientific_drift(tmp_path, split, drift):
    runs, folds = split
    current = {
        key: value
        for line in workflow.dda.WORKFLOW_TEMPLATE.read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
        for key, value in [line.split("=", 1)]
    }
    current.update(workflow.dda._workflow_overrides(workflow.dda.SEARCH_SPACES["uhgp90"], workflow.Path("DATABASE")))
    current.update(workflow.REPORT_OVERRIDES)
    settings = {
        "selection": {
            "min_score": workflow.MIN_SCORE,
            "min_length": workflow.MIN_LENGTH,
            "min_resolved": workflow.MIN_RESOLVED,
        },
        "workflow": current,
        "acceptance": copy.deepcopy(workflow.ACCEPTANCE),
        "retention": workflow.RETENTION,
    }
    if drift == "selection":
        settings["selection"]["min_score"] = 0.8
    elif drift == "workflow":
        settings["workflow"]["msfragger.precursor_mass_lower"] = "-100"
    else:
        settings["acceptance"]["peptide_fdr"] = 0.05
    workflow.record(
        tmp_path / "preflight/COMPLETE.json", {"runs": runs, "folds": folds, "producers": [], "settings": settings}
    )
    with pytest.raises(ValueError, match="Frozen"):
        workflow.frozen(tmp_path)
