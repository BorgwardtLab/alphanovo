"""Target/decoy separation diagnostics.

The harness must report a feature that runs *low* for targets as strongly as one that runs
high, must refuse to score a group it cannot populate, and must never let a no-call
competition state reach a statistic.
"""

import numpy as np
import pandas as pd
import pytest

from kaleidoscope.separation import (
    MIN_SEPARATION_DECOYS,
    MIN_SEPARATION_TARGETS,
    SEPARATION_COLUMNS,
    assess_separation,
    attach_match_mode,
    feature_separation,
)

POPULOUS = 150


@pytest.fixture
def separated_psms() -> pd.DataFrame:
    """One populous genomic group whose targets score above its decoys."""
    return _psm_frame(
        target_values=np.linspace(1.0, 2.0, POPULOUS),
        decoy_values=np.linspace(-2.0, -1.0, POPULOUS),
    )


def _psm_frame(
    target_values: np.ndarray,
    decoy_values: np.ndarray,
    *,
    pool: str = "genomic",
    length: int = 8,
) -> pd.DataFrame:
    sequence = "A" * length
    n = len(target_values) + len(decoy_values)
    return pd.DataFrame(
        {
            "spec_idx": range(n),
            "Sequence": [sequence] * n,
            "competition_state": ["target"] * len(target_values) + ["decoy"] * len(decoy_values),
            "calibration_pool": [pool] * n,
            "feat": np.concatenate([target_values, decoy_values]),
        }
    )


def test_perfect_separation_scores_one(separated_psms: pd.DataFrame) -> None:
    report = feature_separation(separated_psms, ("feat",))
    assert len(report) == 1
    assert report.loc[0, "auc"] == pytest.approx(1.0)
    assert report.loc[0, "auc_strength"] == pytest.approx(1.0)
    assert report.loc[0, "direction"] == "higher_in_targets"
    assert report.loc[0, "reason"] == "ok"


def test_inverted_feature_is_reported_as_equally_strong() -> None:
    """A feature that runs low for targets — absolute mass error — must not read as useless."""
    psms = _psm_frame(
        target_values=np.linspace(-2.0, -1.0, POPULOUS),
        decoy_values=np.linspace(1.0, 2.0, POPULOUS),
    )
    report = feature_separation(psms, ("feat",))
    assert report.loc[0, "auc"] == pytest.approx(0.0)
    assert report.loc[0, "auc_strength"] == pytest.approx(1.0)
    assert report.loc[0, "direction"] == "lower_in_targets"
    assert report.loc[0, "reason"] == "ok"


def test_identical_distributions_score_chance() -> None:
    values = np.linspace(0.0, 1.0, POPULOUS)
    report = feature_separation(_psm_frame(values, values.copy()), ("feat",))
    assert report.loc[0, "auc"] == pytest.approx(0.5)
    assert report.loc[0, "reason"] == "targets_not_separated_from_decoys"


def test_all_ties_score_exactly_chance() -> None:
    """Every value identical: the half-credit tie convention must land on 0.5, not 0 or 1."""
    constant = np.full(POPULOUS, 7.0)
    report = feature_separation(_psm_frame(constant, constant.copy()), ("feat",))
    assert report.loc[0, "auc"] == pytest.approx(0.5)
    assert report.loc[0, "direction"] == "none"


@pytest.mark.parametrize(
    ("n_targets", "n_decoys", "expected"),
    [
        (MIN_SEPARATION_TARGETS - 1, POPULOUS, "fewer_than_100_targets"),
        (POPULOUS, MIN_SEPARATION_DECOYS - 1, "fewer_than_100_decoys"),
    ],
)
def test_underpopulated_group_returns_a_reason_not_a_number(n_targets: int, n_decoys: int, expected: str) -> None:
    psms = _psm_frame(np.linspace(1.0, 2.0, n_targets), np.linspace(-2.0, -1.0, n_decoys))
    report = feature_separation(psms, ("feat",))
    assert report.loc[0, "reason"] == expected
    assert np.isnan(report.loc[0, "auc"])
    assert report.loc[0, "n_targets"] == n_targets
    assert report.loc[0, "n_decoys"] == n_decoys


def test_no_call_states_are_excluded_from_the_statistic(separated_psms: pd.DataFrame) -> None:
    """Collisions and cross-pool decoys carry no label; extreme values there must not move the AUC."""
    baseline = feature_separation(separated_psms, ("feat",)).loc[0, "auc"]
    polluted = pd.concat(
        [
            separated_psms,
            _psm_frame(np.full(50, -99.0), np.full(50, 99.0)).assign(
                competition_state=["target_decoy_collision"] * 50 + ["cross_pool_decoy"] * 50,
                spec_idx=range(10_000, 10_100),
            ),
        ],
        ignore_index=True,
    )
    report = feature_separation(polluted, ("feat",))
    assert len(report) == 1
    assert report.loc[0, "auc"] == pytest.approx(baseline)
    assert report.loc[0, "n_targets"] == POPULOUS
    assert report.loc[0, "n_decoys"] == POPULOUS


def test_length_strata_are_assessed_independently() -> None:
    """Short peptides separate, long ones do not; both verdicts must survive."""
    flat = np.linspace(0.0, 1.0, POPULOUS)
    psms = pd.concat(
        [
            _psm_frame(np.linspace(1.0, 2.0, POPULOUS), np.linspace(-2.0, -1.0, POPULOUS), length=8),
            _psm_frame(flat, flat.copy(), length=12).assign(spec_idx=range(10_000, 10_000 + 2 * POPULOUS)),
        ],
        ignore_index=True,
    )
    report = feature_separation(psms, ("feat",)).set_index("length")
    assert report.loc[8, "reason"] == "ok"
    assert report.loc[8, "auc"] == pytest.approx(1.0)
    assert report.loc[12, "reason"] == "targets_not_separated_from_decoys"


def test_pools_are_assessed_independently(separated_psms: pd.DataFrame) -> None:
    airr = _psm_frame(
        np.linspace(1.0, 2.0, POPULOUS),
        np.linspace(-2.0, -1.0, POPULOUS),
        pool="airr",
    ).assign(spec_idx=range(10_000, 10_000 + 2 * POPULOUS))
    report = feature_separation(pd.concat([separated_psms, airr], ignore_index=True), ("feat",))
    assert sorted(report["calibration_pool"]) == ["airr", "genomic"]


def test_non_finite_values_are_dropped_and_counted(separated_psms: pd.DataFrame) -> None:
    """NaN must reduce the group size rather than propagate into the AUC."""
    holed = separated_psms.copy()
    holed.loc[holed.index[:10], "feat"] = np.nan
    holed.loc[holed.index[-10:], "feat"] = np.inf
    report = feature_separation(holed, ("feat",))
    assert np.isfinite(report.loc[0, "auc"])
    assert report.loc[0, "n_targets"] == POPULOUS - 10
    assert report.loc[0, "n_decoys"] == POPULOUS - 10


def test_multiple_features_share_a_stable_schema(separated_psms: pd.DataFrame) -> None:
    psms = separated_psms.assign(other=separated_psms["feat"] * -1.0)
    report = feature_separation(psms, ("feat", "other"))
    assert list(report.columns) == list(SEPARATION_COLUMNS)
    assert list(report["feature"]) == ["feat", "other"]
    assert report.loc[0, "direction"] == "higher_in_targets"
    assert report.loc[1, "direction"] == "lower_in_targets"


def test_absent_feature_column_fails_loudly(separated_psms: pd.DataFrame) -> None:
    with pytest.raises(AssertionError, match="absent from the PSM table"):
        feature_separation(separated_psms, ("missing",))


def test_duplicate_feature_names_fail_loudly(separated_psms: pd.DataFrame) -> None:
    with pytest.raises(AssertionError, match="distinct"):
        feature_separation(separated_psms, ("feat", "feat"))


def test_assess_separation_rejects_multidimensional_input() -> None:
    with pytest.raises(AssertionError, match="one-dimensional"):
        assess_separation(np.zeros((4, 2)), np.zeros(4))


def test_extra_strata_split_a_group(separated_psms: pd.DataFrame) -> None:
    """Near-isobaric swaps inject apparent ppm error, so routes must be readable apart."""
    routed = separated_psms.assign(
        match_mode=["resolved_sequence"] * POPULOUS + ["bag_resolved"] * POPULOUS,
    )
    report = feature_separation(routed, ("feat",), extra_strata=("match_mode",))
    assert set(report["match_mode"]) == {"resolved_sequence", "bag_resolved"}
    # Every target sits in one route and every decoy in the other, so neither can be scored:
    # the split is real, not cosmetic.
    assert set(report["reason"]) == {"fewer_than_100_targets", "fewer_than_100_decoys"}


def test_extra_strata_appear_in_the_published_columns(separated_psms: pd.DataFrame) -> None:
    routed = separated_psms.assign(match_mode="both")
    report = feature_separation(routed, ("feat",), extra_strata=("match_mode",))
    assert list(report.columns) == [*SEPARATION_COLUMNS, "match_mode"]
    assert report.loc[0, "reason"] == "ok"


def test_absent_extra_stratum_fails_loudly(separated_psms: pd.DataFrame) -> None:
    with pytest.raises(AssertionError, match="extra strata must be present"):
        feature_separation(separated_psms, ("feat",), extra_strata=("match_mode",))


def test_match_mode_labels_each_spectrum_by_its_realization_route() -> None:
    psm_results = pd.DataFrame({"spec_idx": [1, 2, 3]})
    psm_mappings = pd.DataFrame({"spec_idx": [1, 2, 2], "mapping_id": ["m1", "m2", "m3"]})
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m1", "m2", "m3"],
            "match_mode": ["resolved_sequence", "bag_resolved", "resolved_sequence"],
        }
    )
    labelled = attach_match_mode(psm_results, psm_mappings, provenance).set_index("spec_idx")
    assert labelled.loc[1, "match_mode"] == "resolved_sequence"
    # Spectrum 2's two mappings disagree, so it is not assigned either route.
    assert labelled.loc[2, "match_mode"] == "mixed"
    # Spectrum 3 has no mapping at all.
    assert labelled.loc[3, "match_mode"] == "none"


def test_match_mode_labelling_preserves_the_spectrum_population() -> None:
    psm_results = pd.DataFrame({"spec_idx": [1, 2, 3]})
    empty_links = pd.DataFrame({"spec_idx": [], "mapping_id": []})
    provenance = pd.DataFrame({"mapping_id": [], "match_mode": []})
    labelled = attach_match_mode(psm_results, empty_links, provenance)
    assert len(labelled) == 3
    assert set(labelled["match_mode"]) == {"none"}
