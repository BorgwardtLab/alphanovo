"""All-injection discovery must conserve owners and reject conflicting evidence."""

import hashlib

import pandas as pd
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_all_discovery_candidates as candidates
from experiments.metaproteomics_explorations import reinjection_crossfit as crossfit
from experiments.metaproteomics_explorations import reinjection_discovery_comparison as comparison


@pytest.fixture
def physical_evidence():
    runs = [
        {"run": f"r{number}", "injection": number, "mzml": {"path": f"/raw/r{number}.mzML"}} for number in range(1, 13)
    ]
    folds = {
        fold: {"discovery": [row["run"] for row in runs if row["injection"] not in numbers]}
        for fold, numbers in crossfit.FOLDS.items()
    }
    observations, statuses = {}, {}
    for fold, value in folds.items():
        observed, screened = [], []
        for row in runs:
            if row["run"] not in value["discovery"]:
                continue
            sequence = "PEPTIDEAA" if row["injection"] <= 2 else "ALANINEAA"
            normalized = normalize_peptide_sequence(sequence)
            key = {
                "run": row["run"],
                "prediction_row": 0,
                "fold": fold,
                "observation_id": f"{fold}:{row['run']}:0",
                "candidate_id": hashlib.sha256(normalized.encode()).hexdigest(),
            }
            observed.append(
                key
                | {
                    "spec_idx": 1,
                    "sequence": sequence,
                    "modified_sequence": sequence,
                    "normalized_sequence": normalized,
                    "precursor_mz": 500.0,
                    "charge": 2,
                    "score": 0.99,
                    "resolved_positions": len(sequence),
                    "mzml_path": row["mzml"]["path"],
                }
            )
            state = "complete_hit" if row["injection"] == 2 else "complete_no_hit"
            screened.append(
                key
                | {"scan": 1, "status": state, "reason": "", "package_status": state, "chemical_domain_exhausted": True}
            )
        observations[fold] = pd.DataFrame(observed, columns=candidates.OBSERVATION_COLUMNS)
        statuses[fold] = pd.DataFrame(screened, columns=candidates.STATUS_COLUMNS)
    return {"runs": runs, "folds": folds}, observations, statuses


def test_all_discovery_is_not_union_of_retained_fold_candidates(physical_evidence):
    inputs, observations, statuses = physical_evidence
    conflicting_id = observations["B"].loc[observations["B"].run.eq("r1"), "candidate_id"].iloc[0]
    retained_id = observations["B"].loc[observations["B"].run.eq("r3"), "candidate_id"].iloc[0]
    heldout_discovery = crossfit.retain_candidates(observations["B"], statuses["B"])
    assert set(heldout_discovery.loc[heldout_discovery.retained, "candidate_id"]) == {conflicting_id, retained_id}
    merged, screened, retained, _ = candidates._merge_physical(inputs, observations, statuses)
    assert set(zip(merged.run, merged.prediction_row, strict=True)) == {(f"r{number}", 0) for number in range(1, 13)}
    assert merged.observation_id.is_unique
    assert set(screened.observation_id) == set(merged.observation_id)
    assert set(retained.loc[retained.retained, "candidate_id"]) == {retained_id}
    excluded = retained.set_index("candidate_id").loc[conflicting_id]
    assert excluded.observation_count == 2
    assert excluded.status_set == "complete_hit,complete_no_hit"


def test_cross_fold_status_conflict_cannot_be_deduplicated_away(physical_evidence):
    inputs, observations, statuses = physical_evidence
    statuses["C"].loc[statuses["C"].run.eq("r1"), "status"] = "complete_hit"
    with pytest.raises(ValueError, match="disagree"):
        candidates._merge_physical(inputs, observations, statuses)


def test_cross_fold_precursor_conflict_cannot_borrow_other_owner(physical_evidence):
    inputs, observations, statuses = physical_evidence
    observations["C"].loc[observations["C"].run.eq("r1"), "precursor_mz"] = 501.0
    with pytest.raises(ValueError, match="scientific input differs"):
        candidates._merge_physical(inputs, observations, statuses)


def test_missing_physical_owner_is_not_complete_coverage(physical_evidence):
    inputs, observations, statuses = physical_evidence
    observations["C"] = observations["C"].loc[~observations["C"].run.eq("r1")].copy()
    statuses["C"] = statuses["C"].loc[~statuses["C"].run.eq("r1")].copy()
    with pytest.raises(ValueError, match="scientific input differs"):
        candidates._merge_physical(inputs, observations, statuses)


def test_all_injection_yield_is_not_assumed_to_be_an_upper_bound():
    metrics = comparison._metrics(
        {
            "baseline": {"A"},
            "heldout_augmented": {"A", "B"},
            "all_injection_discovery": {"A"},
        },
        "A",
        "normalized_sequence",
    )
    assert metrics["heldout_over_all_yield_value"] == 2
    assert metrics["all_minus_heldout_yield"] == -1
    assert metrics["heldout_only"] == 1
    assert metrics["heldout_over_all_net_extra_yield_value"] is None
    assert metrics["heldout_over_all_net_extra_yield_status"] == "undefined_zero_denominator"


def test_net_extra_ratio_preserves_signed_baseline_losses():
    metrics = comparison._metrics(
        {
            "baseline": {"A", "B"},
            "heldout_augmented": {"A", "B", "C"},
            "all_injection_discovery": {"A"},
        },
        "A",
        "normalized_sequence",
    )
    assert metrics["all_injection_discovery_losses_vs_baseline"] == 1
    assert metrics["heldout_over_all_net_extra_yield_numerator"] == 1
    assert metrics["heldout_over_all_net_extra_yield_denominator"] == -1
    assert metrics["heldout_over_all_net_extra_yield_value"] == -1
    assert metrics["all_minus_heldout_yield"] == -2
