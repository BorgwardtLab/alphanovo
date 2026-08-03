import json

import numpy as np
import pandas as pd
import pytest

import kaleidoscope.competition as competition_module
from kaleidoscope.competition import (
    build_competition_table,
    calibrate_competition_table,
)


def _psms() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": [10, 11],
            "Sequence": ["ACDEFGNPTYK", "ACDEFGNPTYK"],
            "FragmentSequence": ["ACDEFGNPTYK", "ACDEFGPTNYK"],
            "Pattern": ["ACDEFG[NPT]YK", "ACDEFG[NPT]YK"],
            "Score": [0.8, -0.4],
        }
    )


def _realizations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pattern": ["ACDEFG[NPT]YK"] * 3,
            "query_sequence": ["ACDEFGNPTYK"] * 3,
            "resolved_seq": ["ACDEFGNPTYK", "ACDEFGPTNYK", "ACDEFGTPNYK"],
            "match_mode": ["resolved_sequence", "bag_resolved", "bag_resolved"],
            "fragment_exact": [False, True, False],
            "bag_seeded": [False, False, True],
            "category": ["CDS"] * 3,
            "is_decoy": [False] * 3,
            "locus_type": ["genome"] * 3,
            "allele_path": ["reference"] * 3,
        }
    )


def test_unresolved_realizations_remain_one_spectrum_competition():
    competitions, compatible = build_competition_table(_psms(), _realizations())

    assert len(competitions) == competitions["spec_idx"].nunique() == 2
    assert set(competitions["competition_state"]) == {"target"}
    assert competitions.set_index("spec_idx")["n_target_realizations"].to_dict() == {10: 2, 11: 3}
    assert compatible.groupby("spec_idx")["resolved_seq"].agg(set).to_dict() == {
        10: {"ACDEFGNPTYK", "ACDEFGTPNYK"},
        11: {"ACDEFGNPTYK", "ACDEFGPTNYK", "ACDEFGTPNYK"},
    }
    assert all(json.loads(value) == ["CDS"] for value in competitions["compatible_origins"])


def test_fragment_evidence_is_bound_to_each_spectrum():
    psms = pd.DataFrame(
        {
            "spec_idx": [1, 2],
            "Sequence": ["PEPTIDE", "PEPTIDE"],
            "FragmentSequence": ["PEPTIDE", "PEPITDE"],
            "Pattern": ["PEP[TI]DE", "PEP[TI]DE"],
            "Score": [0.9, 0.8],
        }
    )
    realizations = pd.DataFrame(
        {
            "pattern": ["PEP[TI]DE"],
            "query_sequence": ["PEPTIDE"],
            "resolved_seq": ["PEPTIDE"],
            "match_mode": ["both"],
            "fragment_exact": [True],
            "bag_seeded": [False],
            "category": ["CDS"],
            "is_decoy": [False],
            "locus_type": ["genome"],
            "allele_path": ["reference"],
        }
    )

    competitions, compatible = build_competition_table(psms, realizations)

    unresolved = competitions.set_index("spec_idx")["fragment_unresolved_origins"].to_dict()
    assert unresolved == {1: '["CDS"]', 2: "[]"}
    assert compatible.set_index("spec_idx")["fragment_exact"].to_dict() == {1: True, 2: False}


def test_fdr_preserves_negative_source_scores_during_calibration(monkeypatch):
    competitions, _ = build_competition_table(_psms(), _realizations())
    observed_fdr_scores: list[float] = []
    real_ecdf_fdr = competition_module.ecdf_fdr

    def capture_fdr_scores(table, **kwargs):
        observed_fdr_scores.extend(table["Score"])
        return real_ecdf_fdr(table, **kwargs)

    monkeypatch.setattr(competition_module, "ecdf_fdr", capture_fdr_scores)

    result = calibrate_competition_table(competitions, q_cutoff=1.0)

    assert result["Score"].tolist() == [0.8, -0.4]
    assert result["fdr_score"].tolist() == [0.8, -0.4]
    assert observed_fdr_scores == [0.8, -0.4]


def test_incomplete_score_population_is_rejected_without_calibration():
    competitions, _ = build_competition_table(_psms(), _realizations())

    result = calibrate_competition_table(
        competitions,
        q_cutoff=1.0,
        score_population_complete=False,
    )

    assert not result["calibration_valid"].any()
    assert not result["accepted"].any()
    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"score_population_incomplete"}


def test_target_decoy_collision_is_an_explicit_no_call():
    realizations = pd.concat(
        [
            _realizations().iloc[[0]],
            _realizations().iloc[[0]].assign(is_decoy=True),
        ],
        ignore_index=True,
    )
    competitions, _ = build_competition_table(_psms().iloc[[0]], realizations)
    result = calibrate_competition_table(competitions, q_cutoff=1.0).iloc[0]

    assert result["competition_state"] == "target_decoy_collision"
    assert bool(result["has_target"] and result["has_decoy"])
    assert not bool(result["accepted"])
    assert pd.isna(result["Q"])


def test_genomic_and_airr_pools_calibrate_with_separate_null_models():
    rng = np.random.default_rng(4)
    rows = []
    spec_idx = 0
    for state, label, scores in (
        ("target", "T", rng.uniform(0.8, 1.0, 300)),
        ("decoy", "D", rng.uniform(-0.5, 0.0, 100)),
    ):
        for score in scores:
            rows.append(
                {
                    "spec_idx": spec_idx,
                    "Sequence": "PEPTIDEAA",
                    "Score": float(score),
                    "competition_state": state,
                    "calibration_pool": "genomic",
                    "Annotation": "CDS",
                    "Decoy": label,
                }
            )
            spec_idx += 1
    for score in rng.uniform(0.8, 1.0, 300):
        rows.append(
            {
                "spec_idx": spec_idx,
                "Sequence": "PEPTIDEAA",
                "Score": float(score),
                "competition_state": "target",
                "calibration_pool": "airr",
                "Annotation": "IG",
                "Decoy": "T",
            }
        )
        spec_idx += 1
    competitions = pd.DataFrame(rows)
    airr_null_scores = pd.DataFrame(
        {
            "Sequence": ["PEPTIDEAA"] * 100,
            "Score": rng.uniform(-0.5, 0.0, 100),
            "null_replicate": np.arange(100),
            "spec_idx": np.arange(100),
        }
    )

    result = calibrate_competition_table(
        competitions,
        q_cutoff=0.02,
        airr_null_scores=airr_null_scores,
        airr_null_replicates=competition_module.AIRR_NULL_REPLICATES,
    )

    assert result["calibration_valid"].all()
    assert (result["Q"] > 0).all()
    assert result.groupby("calibration_pool")["accepted"].sum().to_dict() == {
        "airr": 300,
        "genomic": 300,
    }

    with pytest.raises(ValueError, match="fixed policy count"):
        calibrate_competition_table(
            competitions,
            q_cutoff=0.02,
            airr_null_scores=airr_null_scores,
            airr_null_replicates=999,
        )
    with pytest.raises(ValueError, match="scores require"):
        calibrate_competition_table(
            competitions,
            q_cutoff=0.02,
            airr_null_scores=airr_null_scores,
            airr_null_replicates=0,
        )


def test_airr_pool_fails_closed_without_empirical_null():
    competitions = pd.DataFrame(
        {
            "spec_idx": np.arange(100),
            "Sequence": ["PEPTIDEAA"] * 100,
            "Score": np.linspace(0.8, 1.0, 100),
            "competition_state": ["target"] * 100,
            "calibration_pool": ["airr"] * 100,
            "Annotation": ["IG"] * 100,
            "Decoy": ["T"] * 100,
        }
    )

    result = calibrate_competition_table(competitions, q_cutoff=0.02)

    assert not result["calibration_valid"].any()
    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"airr_null_unavailable"}


def test_standard_cds_routes_mixed_target_to_genomic_pool():
    realizations = pd.concat(
        [
            _realizations().iloc[[0]],
            _realizations().iloc[[0]].assign(category="IG", locus_type="airr", allele_path="not_applicable"),
        ],
        ignore_index=True,
    )
    competitions, _ = build_competition_table(_psms().iloc[[0]], realizations)
    result = competitions.iloc[0]

    assert result["competition_state"] == "target"
    assert result["calibration_pool"] == "genomic"
    assert result["Annotation"] == result["primary_origin"] == "CDS"
    assert json.loads(result["compatible_origins"]) == ["CDS", "IG"]


def test_airr_routes_mixed_dark_target_to_airr_pool():
    realizations = pd.concat(
        [
            _realizations().iloc[[0]].assign(category="intergenic"),
            _realizations().iloc[[0]].assign(category="IG", locus_type="airr", allele_path="not_applicable"),
        ],
        ignore_index=True,
    )
    competitions, _ = build_competition_table(_psms().iloc[[0]], realizations)
    result = competitions.iloc[0]

    assert result["competition_state"] == "target"
    assert result["calibration_pool"] == "airr"
    assert result["Annotation"] == result["primary_origin"] == "IG"
    assert json.loads(result["compatible_origins"]) == ["IG", "intergenic"]
