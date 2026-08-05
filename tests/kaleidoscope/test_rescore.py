"""Combined calibration score.

The rescorer is apparatus for deciding whether a combined score is worth promoting, not a
promoted component. These tests defend the properties that make its verdict trustworthy: it
never trains on ambiguity, never scores a spectrum with a model that saw it, and declines
rather than guesses when the evidence is thin.
"""

import numpy as np
import pandas as pd
import pytest

from kaleidoscope.competition import statistical_control_contract
from kaleidoscope.rescore import (
    MIN_RESCORE_DECOYS,
    MIN_RESCORE_TARGETS,
    combined_score,
    usable_features,
)

FEATURES = ("Score", "precursor_ppm_abs", "precursor_charge")


def _competition(n_targets: int, n_decoys: int, *, seed: int = 3) -> pd.DataFrame:
    """A separable genomic competition with two informative features."""
    rng = np.random.default_rng(seed)
    total = n_targets + n_decoys
    return pd.DataFrame(
        {
            "spec_idx": np.arange(total),
            "Sequence": ["PEPTIDEAA"] * total,
            "competition_state": ["target"] * n_targets + ["decoy"] * n_decoys,
            "calibration_pool": ["genomic"] * total,
            "Score": np.concatenate([rng.normal(1.0, 1.0, n_targets), rng.normal(-1.0, 1.0, n_decoys)]),
            "precursor_ppm_abs": np.concatenate([rng.gamma(2.0, 2.0, n_targets), rng.gamma(6.0, 8.0, n_decoys)]),
            "precursor_charge": rng.integers(2, 5, total).astype(float),
        }
    )


def test_a_feature_missing_for_some_labelled_rows_is_excluded() -> None:
    """An absent beam leaves score_delta all-NaN; imputing it would invent evidence."""
    psms = _competition(600, 600).assign(score_delta=np.nan)
    assert "score_delta" not in usable_features(psms, (*FEATURES, "score_delta"))
    assert usable_features(psms, (*FEATURES, "score_delta")) == FEATURES


def test_an_absent_column_is_simply_not_offered() -> None:
    psms = _competition(600, 600)
    assert usable_features(psms, ("Score", "not_a_column")) == ("Score",)


def test_rescoring_improves_separation_when_features_are_complementary() -> None:
    psms = _competition(900, 900)
    scores, outcome = combined_score(psms, FEATURES)
    assert outcome.applied
    assert outcome.reason == "ok"
    assert set(outcome.weights) == set(FEATURES)
    # Targets were drawn with higher Score and lower mass error, so the fitted directions must
    # reflect that rather than merely fitting noise.
    assert outcome.weights["Score"] > 0
    assert outcome.weights["precursor_ppm_abs"] < 0
    assert len(scores) == len(psms)
    assert np.isfinite(scores).all()


def test_no_call_states_never_train_the_model() -> None:
    """Collisions carry extreme values; if they trained the model the weights would move."""
    clean = _competition(900, 900)
    polluted = pd.concat(
        [
            clean,
            clean.head(400).assign(
                competition_state="target_decoy_collision",
                Score=999.0,
                precursor_ppm_abs=999.0,
                spec_idx=np.arange(10_000, 10_400),
            ),
        ],
        ignore_index=True,
    )
    _, clean_outcome = combined_score(clean, FEATURES)
    _, polluted_outcome = combined_score(polluted, FEATURES)
    assert clean_outcome.n_targets == polluted_outcome.n_targets
    assert clean_outcome.n_decoys == polluted_outcome.n_decoys
    for name in FEATURES:
        assert polluted_outcome.weights[name] == pytest.approx(clean_outcome.weights[name], rel=1e-6)


@pytest.mark.parametrize(
    ("n_targets", "n_decoys"),
    [(MIN_RESCORE_TARGETS - 1, 900), (900, MIN_RESCORE_DECOYS - 1)],
)
def test_a_thin_population_falls_back_to_the_raw_score(n_targets: int, n_decoys: int) -> None:
    psms = _competition(n_targets, n_decoys)
    scores, outcome = combined_score(psms, FEATURES)
    assert not outcome.applied
    assert outcome.reason == "insufficient_labelled_population"
    np.testing.assert_array_equal(scores, psms["Score"].to_numpy())


def test_a_single_usable_feature_declines_rather_than_combining_nothing() -> None:
    psms = _competition(900, 900).drop(columns=["precursor_ppm_abs", "precursor_charge"])
    scores, outcome = combined_score(psms, FEATURES)
    assert not outcome.applied
    assert outcome.reason == "fewer_than_two_usable_features"
    np.testing.assert_array_equal(scores, psms["Score"].to_numpy())


def test_scores_are_reproducible_for_a_fixed_seed() -> None:
    psms = _competition(900, 900)
    first, _ = combined_score(psms, FEATURES, seed=11)
    second, _ = combined_score(psms, FEATURES, seed=11)
    np.testing.assert_allclose(first, second)


def test_a_different_fold_seed_changes_the_cross_fitted_scores() -> None:
    """Cross-fitting is real: a spectrum's score depends on which fold held it out."""
    psms = _competition(900, 900)
    first, _ = combined_score(psms, FEATURES, seed=11)
    second, _ = combined_score(psms, FEATURES, seed=12)
    assert not np.allclose(first, second)


def test_constant_feature_does_not_produce_a_degenerate_scale() -> None:
    psms = _competition(900, 900).assign(precursor_charge=2.0)
    scores, outcome = combined_score(psms, FEATURES)
    assert outcome.applied
    assert np.isfinite(scores).all()


def test_the_contract_still_declares_the_raw_score() -> None:
    """The rescorer is not wired into calibration; measurement said it was not worth promoting."""
    contract = statistical_control_contract(0.01, score_population_complete=True)
    assert contract["calibration_score"] == "raw AlphaNovo score"
