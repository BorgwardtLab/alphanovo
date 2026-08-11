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


def test_candidate_set_identity_distinguishes_allele_paths():
    psms = _psms().iloc[[0]]
    reference = _realizations().iloc[[0]]
    reference_id = build_competition_table(psms, reference)[0].loc[0, "candidate_set_id"]
    both_paths = pd.concat([reference, reference.assign(allele_path="alternate")], ignore_index=True)

    competitions, compatible = build_competition_table(psms, both_paths)

    assert len(compatible) == 2
    assert competitions.loc[0, "candidate_set_id"] != reference_id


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


def test_bag_seeded_protections_are_bound_to_each_spectrum():
    source = "ACDEFGHIK"
    alternate = "SSDEFGHIK"
    pattern = "[AC]DEFGHIK"
    psms = pd.DataFrame(
        {
            "spec_idx": [1, 2, 3],
            "Sequence": [source, source, source],
            "FragmentSequence": [source, source, alternate],
            "Pattern": [pattern, pattern, pattern],
            "ProtectedResidues": [("C",), (), ("C",)],
            "Score": [0.9, 0.8, 0.7],
        }
    )
    realizations = pd.DataFrame(
        {
            "pattern": [pattern],
            "query_sequence": [source],
            "resolved_seq": [alternate],
            "match_mode": ["bag_resolved"],
            "fragment_exact": [True],
            "bag_seeded": [True],
            "category": ["CDS"],
            "is_decoy": [False],
            "locus_type": ["genome"],
            "allele_path": ["reference"],
        }
    )

    competitions, compatible = build_competition_table(psms, realizations)

    assert compatible["spec_idx"].tolist() == [2, 3]
    assert compatible.set_index("spec_idx")["fragment_exact"].to_dict() == {2: False, 3: True}
    assert competitions.set_index("spec_idx")["competition_state"].to_dict() == {
        1: "unmapped",
        2: "target",
        3: "target",
    }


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
        # 0.05, not 0.02. This fixture holds the minimum 100 decoys, and the Clopper-Pearson bound
        # on a zero-decoy tail is 3/100, so the tightest FDR these decoys can certify is
        # 400 * 0.03 / 300 = 0.04. Asking for 0.02 would make this pool-routing test fail on
        # arithmetic instead. Scaling the fixture up is not an option: at larger n the DKW
        # goodness-of-fit band tightens and these uniform scores stop fitting the mixture at all.
        q_cutoff=0.05,
        airr_null_scores=airr_null_scores,
        airr_null_replicates=competition_module.AIRR_NULL_REPLICATES,
    )

    # Q is defined over target rows only, so a decoy row is deliberately not "calibrated" and
    # carries NaN. Both were true of decoys before Q became target-only; asserting over the whole
    # frame would now be asserting the old estimator's population.
    targets = result["competition_state"].eq("target")
    assert result.loc[targets, "calibration_valid"].all()
    assert (result.loc[targets, "Q"] > 0).all()
    assert result.loc[~targets, "Q"].isna().all()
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


def _state_matrix_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    psms = pd.DataFrame(
        {
            "spec_idx": [5, 40, 11, 27, 3, 18],
            "Sequence": ["AAAK", "BBBK", "CCCK", "DDDK", "EEEK", "FFFK"],
            "FragmentSequence": ["AAAK", "BBBK", "CCCK", "DDDK", "EEEK", "FFFK"],
            "Pattern": ["AAA[KR]", "BBB[KR]", "CCC[KR]", "DDD[KR]", "EEE[KR]", "FFF[KR]"],
            "Score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        }
    )
    realizations = pd.DataFrame(
        {
            "pattern": [
                "AAA[KR]",
                "AAA[KR]",
                "AAA[KR]",
                "BBB[KR]",
                "BBB[KR]",
                "CCC[KR]",
                "CCC[KR]",
                "DDD[KR]",
                "DDD[KR]",
                "EEE[KR]",
                "EEE[KR]",
            ],
            "query_sequence": ["AAAK"] * 3 + ["BBBK"] * 2 + ["CCCK"] * 2 + ["DDDK"] * 2 + ["EEEK"] * 2,
            "resolved_seq": [
                "AAAK",
                "AAAR",
                "AAAK",
                "BBBK",
                "BBBR",
                "CCCK",
                "CCCR",
                "DDDK",
                "DDDK",
                "EEEK",
                "EEER",
            ],
            "match_mode": ["resolved_sequence", "bag_resolved", "bag_resolved"] + ["resolved_sequence"] * 8,
            "fragment_exact": [False, False, True] + [False] * 8,
            "bag_seeded": [False, True, False] + [False] * 8,
            "category": [
                "CDS",
                "ncRNA",
                "off-frame-CDS",
                "IG",
                "intergenic",
                "intronic",
                "CDS",
                "CDS",
                "CDS",
                "IG",
                "antisense",
            ],
            "is_decoy": [False, False, False, False, False, True, True, False, True, True, True],
            "locus_type": [
                "genome",
                "genome",
                "genome",
                "airr",
                "genome",
                "genome",
                "genome",
                "genome",
                "genome",
                "airr",
                "genome",
            ],
            "allele_path": [
                "reference",
                "reference",
                "reference",
                "not_applicable",
                "reference",
                "reference",
                "reference",
                "reference",
                "reference",
                "not_applicable",
                "reference",
            ],
        }
    )
    return psms, realizations


def _state_matrix_expected() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": [5, 40, 11, 27, 3, 18],
            "Sequence": ["AAAK", "BBBK", "CCCK", "DDDK", "EEEK", "FFFK"],
            "FragmentSequence": ["AAAK", "BBBK", "CCCK", "DDDK", "EEEK", "FFFK"],
            "Pattern": ["AAA[KR]", "BBB[KR]", "CCC[KR]", "DDD[KR]", "EEE[KR]", "FFF[KR]"],
            "Score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            "candidate_set_id": [
                "ee009f2fd7f3f13339f49aed117017d5d8cd5e7652bce34ec17c92bc4fdbf89b",
                "4c9d2f195d4b3bc1d693801382716bc0b30931a12bb69c2152e70aa1ecb5fbfd",
                "4eb94eac33b36fb258fe4e585a4b2ff94711564c4218432c7ca8b6c1e61266f8",
                "18bd6bf534b358e585216b2e329fcb0048c7d03ddb3a5891e9eb4701a3162968",
                "6a2094ed3c3a01dea6700f6040bce6f2a4d669447b477fc9ca9b45cca2902cd8",
                "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
            ],
            "competition_state": [
                "target",
                "target",
                "decoy",
                "target_decoy_collision",
                "cross_pool_decoy",
                "unmapped",
            ],
            "calibration_pool": ["genomic", "airr", "genomic", pd.NA, pd.NA, pd.NA],
            "Annotation": ["CDS", "IG", "CDS", pd.NA, pd.NA, pd.NA],
            "Decoy": ["T", "T", "D", pd.NA, pd.NA, pd.NA],
            "has_target": [True, True, False, True, False, False],
            "has_decoy": [False, False, True, True, True, False],
            "n_target_realizations": [2, 2, 0, 1, 0, 0],
            "n_decoy_realizations": [0, 0, 2, 1, 2, 0],
            "compatible_origins": [
                '["CDS", "off-frame-CDS", "ncRNA"]',
                '["IG", "intergenic"]',
                "[]",
                '["CDS"]',
                "[]",
                "[]",
            ],
            "decoy_origins": [
                "[]",
                "[]",
                '["CDS", "intronic"]',
                '["CDS"]',
                '["IG", "antisense"]',
                "[]",
            ],
            "precursor_origins": ['["CDS"]', '["IG", "intergenic"]', "[]", '["CDS"]', "[]", "[]"],
            "fragment_unresolved_origins": ['["off-frame-CDS", "ncRNA"]', "[]", "[]", "[]", "[]", "[]"],
            "primary_origin": ["CDS", "IG", pd.NA, "CDS", pd.NA, pd.NA],
            "decoy_primary_origin": [pd.NA, pd.NA, "CDS", "CDS", "IG", pd.NA],
        }
    )


def test_competition_table_publishes_every_state_with_stable_columns():
    psms, realizations = _state_matrix_inputs()

    competitions, compatible = build_competition_table(psms, realizations)

    pd.testing.assert_frame_equal(competitions, _state_matrix_expected())
    assert set(competitions["competition_state"]) == competition_module.COMPETITION_STATES
    assert compatible["spec_idx"].tolist() == [5, 5, 5, 40, 40, 11, 11, 27, 27, 3, 3]


def test_collision_publishes_decoy_origins_while_staying_a_no_call():
    """Decoy evidence survives the collision no-call.

    A per-category FDR numerator is unidentifiable when a spectrum carrying decoy
    evidence publishes no decoy category, so the collision must publish one even
    though ``Annotation`` still refuses to call it.
    """
    psms, realizations = _state_matrix_inputs()

    competitions = build_competition_table(psms, realizations)[0].set_index("spec_idx")
    collision, pure_target, pure_decoy = competitions.loc[27], competitions.loc[5], competitions.loc[11]

    assert collision["competition_state"] == "target_decoy_collision"
    assert collision["decoy_primary_origin"] == "CDS"
    assert json.loads(collision["decoy_origins"]) == ["CDS"]
    assert pd.isna(collision["Annotation"])
    assert pd.isna(collision["Decoy"])
    assert pd.isna(collision["calibration_pool"])

    assert pure_target["competition_state"] == "target"
    assert pd.isna(pure_target["decoy_primary_origin"])
    assert json.loads(pure_target["decoy_origins"]) == []

    assert pure_decoy["competition_state"] == "decoy"
    assert pure_decoy["decoy_primary_origin"] == pure_decoy["Annotation"] == "CDS"
    assert json.loads(pure_decoy["decoy_origins"]) == ["CDS", "intronic"]


def test_shuffled_candidate_rows_preserve_output_and_input_order(monkeypatch):
    psms, realizations = _state_matrix_inputs()
    shuffled = build_competition_table(psms, realizations)[1].sample(frac=1.0, random_state=11)
    monkeypatch.setattr(competition_module, "compatible_realizations", lambda *_args, **_kwargs: shuffled)

    competitions, compatible = build_competition_table(psms, realizations)

    pd.testing.assert_frame_equal(competitions, _state_matrix_expected())
    assert compatible is shuffled
