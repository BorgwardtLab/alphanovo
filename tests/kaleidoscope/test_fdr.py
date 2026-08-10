import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from kaleidoscope.fdr import (
    CALIBRATION_DECOYS_MIN,
    NULL_TAIL_ALPHA,
    _binomial_upper_bound,
    _merged_length_runs,
    _running_min_q,
    _tail_and_local_counts,
    ecdf_fdr,
    empirical_replicate_fdr,
)


def _poisson_limit(count: int) -> float:
    """Return the exact one-sided Poisson upper limit, derived independently of the implementation.

    ``fdr`` reaches this through ``gammaincinv``; the chi-square quantile is the textbook
    equivalent, so agreement here is a cross-check rather than a restatement.
    """
    return float(chi2.ppf(1.0 - NULL_TAIL_ALPHA, 2 * (count + 1)) / 2.0)


def make_df(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    anchor_targets = rng.normal(0.8, 0.08, 300)
    decoys = rng.normal(-0.2, 0.08, 200)
    noncoding = np.concatenate([rng.normal(0.8, 0.08, 100), rng.normal(-0.2, 0.08, 100)])
    rows = [
        *[("CDS", "T", float(score)) for score in anchor_targets],
        *[("CDS", "D", float(score)) for score in decoys],
        *[("intronic", "T", float(score)) for score in noncoding],
    ]
    table = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score"])
    table["UniqueGenome"] = "All"
    table["Sequence"] = "P" * 10
    return table


def test_valid_group_adds_positive_q_and_diagnostics():
    result = ecdf_fdr(make_df())

    assert {
        "pi",
        "PEP",
        "Q",
        "calibration_valid",
        "calibration_reason",
        "calibration_n_targets",
        "calibration_n_decoys",
        "calibration_target_decoy_auc",
        "calibration_length_stratum",
    } <= set(result.columns)
    # Q is defined over target rows, so only they are calibrated. The 200 CDS decoy rows are the
    # null reference and now carry Q=NA with `q_defined_over_targets_only`; before that change all
    # 700 rows in this fixture were marked calibration_valid.
    targets = result.loc[result["Decoy"].eq("T")]
    decoys = result.loc[result["Decoy"].eq("D")]
    assert targets["calibration_valid"].all()
    assert set(targets["calibration_reason"]) == {"ok"}
    assert (targets["Q"] > 0).all()
    assert (targets["Q"] <= 1).all()
    assert not decoys["calibration_valid"].any()
    assert decoys["Q"].isna().all()
    assert set(decoys["calibration_reason"]) == {"q_defined_over_targets_only"}
    assert result["Score"].min() < 0


def test_q_is_nonincreasing_as_score_increases():
    result = ecdf_fdr(make_df())
    ordered = result.loc[result["Annotation"].eq("intronic")].sort_values("Score")

    assert np.all(np.diff(ordered["Q"].to_numpy()) <= 1e-12)


def test_sparse_group_with_its_own_decoy_distribution_fails_closed_without_borrowing():
    """A stratum the merge rule keeps separate must live on its own evidence or fail closed.

    Its 120 decoys sit far enough above the length-10 decoys that no DKW band reaches across, so
    the two lengths stay two strata and the 40 anchor targets are all this one has.
    """
    rng = np.random.default_rng(101)
    valid = make_df()
    sparse = pd.DataFrame(
        {
            "Annotation": "CDS",
            "Decoy": ["T"] * 40 + ["D"] * 120,
            "Score": np.r_[rng.normal(1.8, 0.08, 40), rng.normal(1.5, 0.08, 120)],
            "UniqueGenome": "All",
            "Sequence": "P" * 9,
        }
    )

    result = ecdf_fdr(pd.concat([valid, sparse], ignore_index=True))
    sparse_result = result.loc[result["Sequence"].str.len().eq(9)]

    assert set(sparse_result["calibration_length_stratum"]) == {"9"}
    assert not sparse_result["calibration_valid"].any()
    assert sparse_result["Q"].isna().all()
    assert set(sparse_result["calibration_reason"]) == {"fewer_than_100_anchor_targets"}
    valid_group = result.loc[result["Sequence"].str.len().eq(10)]
    assert set(valid_group["calibration_length_stratum"]) == {"10"}
    assert valid_group.loc[valid_group["Decoy"].eq("T"), "calibration_valid"].all()


def _decoy_sample(rng: np.random.Generator, count: int, centre: float = 0.0) -> np.ndarray:
    """Draw one stratum's decoy scores. Unit spread keeps ``centre`` readable as an effect size."""
    return rng.normal(centre, 1.0, count)


def test_adjacent_lengths_drawn_from_one_distribution_merge():
    rng = np.random.default_rng(11)

    runs = _merged_length_runs({8: _decoy_sample(rng, 400), 9: _decoy_sample(rng, 400)})

    assert runs == [[8, 9]]


def test_adjacent_lengths_drawn_from_different_distributions_stay_apart():
    rng = np.random.default_rng(11)

    runs = _merged_length_runs({8: _decoy_sample(rng, 400), 9: _decoy_sample(rng, 400, centre=5.0)})

    assert runs == [[8], [9]]


def test_merging_is_transitive_along_a_run_of_adjacent_lengths():
    """Four indistinguishable lengths become one stratum, not two pairs and a leftover."""
    rng = np.random.default_rng(3)

    runs = _merged_length_runs({length: _decoy_sample(rng, 300) for length in (8, 9, 10, 11)})

    assert runs == [[8, 9, 10, 11]]


def test_a_run_of_merged_lengths_ends_where_the_decoy_distribution_moves():
    rng = np.random.default_rng(4)
    by_length = {
        8: _decoy_sample(rng, 300),
        9: _decoy_sample(rng, 300),
        10: _decoy_sample(rng, 300, centre=5.0),
        11: _decoy_sample(rng, 300, centre=5.0),
    }

    assert _merged_length_runs(by_length) == [[8, 9], [10, 11]]


def test_stratum_below_the_decoy_minimum_merges_upward_untested():
    """The documented fallback, shown where it costs something.

    Length 9 is drawn 50 units away from length 8 and would never survive the KS test, but it
    holds one decoy fewer than the floor every calibration gate needs, so it is merged rather than
    left to fail alone. Length 10 has the same distribution as 9 and enough decoys to be tested,
    and is duly kept apart.
    """
    rng = np.random.default_rng(5)
    by_length = {
        8: _decoy_sample(rng, 400),
        9: _decoy_sample(rng, CALIBRATION_DECOYS_MIN - 1, centre=50.0),
        10: _decoy_sample(rng, 400, centre=50.0),
    }

    assert _merged_length_runs(by_length) == [[8, 9], [10]]


def test_stratum_at_the_decoy_minimum_is_tested_and_can_refuse():
    rng = np.random.default_rng(5)
    by_length = {8: _decoy_sample(rng, 400), 9: _decoy_sample(rng, CALIBRATION_DECOYS_MIN, centre=50.0)}

    assert _merged_length_runs(by_length) == [[8], [9]]


def test_length_with_no_decoys_of_its_own_joins_its_neighbour():
    """A length carrying only target rows is still a stratum and still has to be placed."""
    rng = np.random.default_rng(6)

    runs = _merged_length_runs({8: np.empty(0, dtype=float), 9: _decoy_sample(rng, 400)})

    assert runs == [[8, 9]]


def test_published_length_stratum_names_the_lengths_calibrated_together():
    rng = np.random.default_rng(23)
    frames = []
    for length, centre in ((8, 0.0), (9, 0.0), (12, 1.5)):
        frames.append(
            pd.DataFrame(
                {
                    "Annotation": ["CDS"] * 350 + ["intronic"] * 100,
                    "Decoy": ["T"] * 200 + ["D"] * 150 + ["T"] * 100,
                    "Score": np.r_[
                        rng.normal(centre + 0.8, 0.08, 200),
                        rng.normal(centre, 0.08, 150),
                        rng.normal(centre + 0.4, 0.3, 100),
                    ],
                    "Sequence": "P" * length,
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)

    result = ecdf_fdr(table)

    assert set(result["calibration_length_stratum"]) == {"8-9", "12"}
    for label, stratum in result.groupby("calibration_length_stratum"):
        lengths = sorted(set(stratum["Sequence"].str.len()))
        assert label == (str(lengths[0]) if len(lengths) == 1 else f"{lengths[0]}-{lengths[-1]}")
        # The label is only auditable if the calibration really used those rows and no others: the
        # decoy count each row was assessed on is every decoy of the labelled lengths.
        assert set(stratum["calibration_n_decoys"]) == {int(stratum["Decoy"].eq("D").sum())}
    merged = result.loc[result["calibration_length_stratum"].eq("8-9")]
    assert int(merged["calibration_n_decoys"].iloc[0]) == 300
    assert merged.loc[merged["Decoy"].eq("T"), "calibration_valid"].all()


def test_equal_target_decoy_scores_fail_closed():
    table = pd.DataFrame(
        {
            "Sequence": ["PEPTIDEAA"] * 200,
            "Annotation": ["CDS"] * 200,
            "Decoy": ["T"] * 100 + ["D"] * 100,
            "Score": [0.9] * 200,
        }
    )

    result = ecdf_fdr(table)

    assert not result["calibration_valid"].any()
    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"anchor_targets_not_better_than_decoys"}


def test_target_scores_not_better_than_decoys_fail_closed():
    table = pd.DataFrame(
        {
            "Sequence": ["PEPTIDEAA"] * 200,
            "Annotation": ["CDS"] * 200,
            "Decoy": ["T"] * 100 + ["D"] * 100,
            "Score": np.r_[np.linspace(-1.0, -0.5, 100), np.linspace(0.5, 1.0, 100)],
        }
    )

    result = ecdf_fdr(table)

    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"anchor_targets_not_better_than_decoys"}


def test_weak_target_decoy_separation_fails_significance_gate():
    table = pd.DataFrame(
        {
            "Sequence": ["PEPTIDEAA"] * 200,
            "Annotation": ["CDS"] * 200,
            "Decoy": ["T"] * 100 + ["D"] * 100,
            "Score": [0.0] * 49 + [1.0] * 51 + [0.0] * 51 + [1.0] * 49,
        }
    )

    result = ecdf_fdr(table)

    assert result["calibration_target_decoy_auc"].iloc[0] > 0.5
    assert result["calibration_target_decoy_pvalue"].iloc[0] > 0.01
    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"anchor_target_decoy_separation_not_significant"}


def test_misspecified_annotation_mixture_fails_goodness_of_fit():
    table = make_df()
    rng = np.random.default_rng(10)
    table.loc[table["Annotation"].eq("intronic"), "Score"] = rng.normal(0.3, 0.05, 200)

    result = ecdf_fdr(table)
    coding = result.loc[result["Annotation"].eq("CDS")]
    intronic = result.loc[result["Annotation"].eq("intronic")]

    assert coding.loc[coding["Decoy"].eq("T"), "calibration_valid"].all()
    assert not intronic["calibration_valid"].any()
    assert intronic["Q"].isna().all()
    assert set(intronic["calibration_reason"]) == {"annotation_mixture_misfit"}
    assert intronic["calibration_gof_distance"].iloc[0] > intronic["calibration_gof_bound"].iloc[0]


def test_zero_anchor_decoys_calibrates_instead_of_refusing() -> None:
    """An anchor set with no decoys of its own is calibrated against the pooled null.

    Zero anchor decoys is the clean limiting case of the Peptide-PRISM subtraction, not a
    degenerate one: it says the anchor holds no measured false members, so the subtracted target
    ECDF is the plain target ECDF. Refusing only at exactly zero, while trusting the same point
    estimate at one, denied a Q-value to 21% of the corpus's known-real CDS controls -- and did so
    on the samples whose anchor sets were cleanest. Error control is unaffected: the pooled decoys
    below, not the anchor decoys, are the null the Q-value is measured against.
    """
    rng = np.random.default_rng(12)
    table = pd.DataFrame(
        [
            *[("CDS", "T", float(score)) for score in rng.normal(1.0, 0.1, 300)],
            *[("intronic", "D", float(score)) for score in rng.normal(0.0, 0.1, 100)],
        ],
        columns=["Annotation", "Decoy", "Score"],
    )
    table["Sequence"] = "PEPTIDEAA"

    result = ecdf_fdr(table)

    targets = result[result["Decoy"].eq("T")]
    assert (result["calibration_n_anchor_decoys"] == 0).all()
    assert targets["calibration_valid"].all()
    assert targets["Q"].notna().all()
    assert "no_anchor_decoys" not in set(result["calibration_reason"])


def test_anchor_component_with_no_positive_count_is_not_identifiable() -> None:
    table = pd.DataFrame(
        {
            "Sequence": ["PEPTIDEAA"] * 200,
            "Annotation": ["CDS"] * 200,
            "Decoy": ["T"] * 100 + ["D"] * 100,
            "Score": np.r_[np.linspace(0.8, 1.0, 100), np.linspace(0.0, 0.2, 100)],
        }
    )

    result = ecdf_fdr(table)

    assert not result["calibration_valid"].any()
    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"anchor_target_component_not_identifiable"}


def test_mixture_simulation_controls_empirical_psm_fdr_conservatively() -> None:
    observed_fdp = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        components = [
            ("CDS", "T", rng.normal(2.5, 1.0, 1000), False),
            ("CDS", "T", rng.normal(0.0, 1.0, 500), True),
            ("CDS", "D", rng.normal(0.0, 1.0, 1000), True),
            ("intronic", "T", rng.normal(2.5, 1.0, 500), False),
            ("intronic", "T", rng.normal(0.0, 1.0, 1500), True),
        ]
        rows = [
            (annotation, label, float(score), is_false)
            for annotation, label, scores, is_false in components
            for score in scores
        ]
        table = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score", "is_false"])
        table["Sequence"] = "PEPTIDEAA"

        result = ecdf_fdr(table)
        selected = result.loc[result["Decoy"].eq("T") & result["Q"].le(0.1)]

        assert result.loc[result["Decoy"].eq("T"), "calibration_valid"].all()
        # Power floor, not a contract. The Clopper-Pearson tail bound is deliberately more
        # conservative than the Laplace estimate it replaced, so this dropped from >1000 to
        # 912-1086 across these eight seeds against 1,500 true targets; restricting the observed
        # mixture to target rows returned it to 999-1180. It guards against the estimator becoming
        # useless, not against it becoming cautious.
        assert len(selected) > 900
        observed_fdp.append(float(selected["is_false"].mean()))

    # The actual contract. Realized FDP peaks at 0.0435 over these seeds at a nominal 0.1, i.e.
    # conservative by ~2.3x. Dropping the 1,000 pure-null CDS decoy rows from the observed mixture
    # raised it from 0.0376: the estimator is measurably less conservative and still controls.
    assert max(observed_fdp) <= 0.1


def test_null_tail_bound_is_the_rule_of_three_when_no_decoy_clears_the_threshold() -> None:
    """Zero decoys above a threshold must bound the null rate, never estimate it as near-zero.

    This is the defect the bound replaced: the previous Laplace form reported ``1 / n_decoys``,
    which made the expected false-discovery count shrink with the annotation's own row count.
    """
    bound = float(_binomial_upper_bound(np.array([0.0]), 1000, 0.05)[0])

    assert bound == pytest.approx(3.0 / 1000, rel=0.02)
    assert bound > 0.0


def test_null_tail_bound_grows_with_the_decoy_count_and_saturates_at_one() -> None:
    bounds = _binomial_upper_bound(np.array([0.0, 1.0, 10.0, 100.0]), 1000, NULL_TAIL_ALPHA)

    assert (np.diff(bounds) > 0).all()
    assert (bounds <= 1.0).all()
    assert float(_binomial_upper_bound(np.array([1000.0]), 1000, NULL_TAIL_ALPHA)[0]) == 1.0


def test_q_value_floor_does_not_shrink_with_annotation_size() -> None:
    """Two annotations with identical scores must earn the same confidence.

    Under the previous estimator the smaller annotation reported a proportionally smaller
    Q, because the expected false count carried a factor of ``n_annotation / n_decoys``.
    """
    rng = np.random.default_rng(0)
    # Each annotation carries both components, otherwise the mixture cannot fit the reference and
    # the goodness-of-fit gate rejects it before any Q is produced. The anchor needs strictly more
    # targets than decoys for `_subtracted_target_ecdf` to be identifiable.
    rows = [
        *[("CDS", "T", float(s)) for s in rng.normal(0.8, 0.08, 800)],
        *[("CDS", "D", float(s)) for s in rng.normal(-0.2, 0.08, 300)],
    ]
    for annotation, size in (("intronic", 60), ("intergenic", 600)):
        rows += [(annotation, "T", float(s)) for s in rng.normal(0.8, 0.08, size)]
        rows += [(annotation, "T", float(s)) for s in rng.normal(-0.2, 0.08, size)]
    table = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score"])
    table["Sequence"] = "PEPTIDEAA"

    result = ecdf_fdr(table)
    floors = result[result["calibration_valid"]].groupby("Annotation")["Q"].min()

    assert floors["intronic"] == pytest.approx(floors["intergenic"], rel=0.25)


def _relabelled_decoy_table(floating_annotation: str) -> pd.DataFrame:
    """Build one stratum whose 300 floating decoy rows belong to ``floating_annotation``.

    The anchor carries a null component the size of its decoy set, which is the premise
    ``_subtracted_target_ecdf`` deconvolves; without it the anchor target rows alone cannot be a
    mixture of the subtracted component and the decoys, and the fit is correctly rejected.
    """
    rng = np.random.default_rng(0)
    rows = [
        *[("CDS", "T", float(score)) for score in rng.normal(0.8, 0.08, 400)],
        *[("CDS", "T", float(score)) for score in rng.normal(-0.2, 0.08, 150)],
        *[("CDS", "D", float(score)) for score in rng.normal(-0.2, 0.08, 150)],
    ]
    for annotation in ("intronic", "intergenic"):
        rows += [(annotation, "T", float(score)) for score in rng.normal(0.8, 0.08, 100)]
        rows += [(annotation, "T", float(score)) for score in rng.normal(-0.2, 0.08, 100)]
    rows += [(floating_annotation, "D", float(score)) for score in rng.normal(-0.2, 0.08, 300)]
    table = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score"])
    table["Sequence"] = "PEPTIDEAA"
    return table


def test_q_is_the_target_only_fdr_and_ignores_which_annotation_owns_a_decoy() -> None:
    """Decoy rows are null reference evidence for the stratum, never data for one annotation.

    Both tables hold the same 450 decoy scores, the same anchor, and the same target rows; they
    differ only in which non-anchor annotation the 300 floating decoy rows are labelled with. The
    pooled null, the anchor deconvolution and the DKW budget are therefore identical, so every
    target Q must be identical too. When those rows entered their annotation's observed mixture
    the best intronic Q was 0.03318 while owning them and 0.01157 while not, 2.87x on the same
    evidence, and an FDR over a target-union-decoy population that acceptance can never report.
    """
    owned = ecdf_fdr(_relabelled_decoy_table("intronic"))
    disowned = ecdf_fdr(_relabelled_decoy_table("intergenic"))
    owned_targets = owned.loc[owned["Decoy"].eq("T")]
    disowned_targets = disowned.loc[disowned["Decoy"].eq("T")]

    assert owned_targets["calibration_valid"].all()
    assert owned_targets["Q"].to_numpy() == pytest.approx(disowned_targets["Q"].to_numpy())
    assert owned_targets["pi"].to_numpy() == pytest.approx(disowned_targets["pi"].to_numpy())

    owned_decoys = owned.loc[owned["Decoy"].eq("D")]
    assert owned_decoys["Q"].isna().all()
    assert owned_decoys["PEP"].isna().all()
    assert not owned_decoys["calibration_valid"].any()
    assert set(owned_decoys["calibration_reason"]) == {"q_defined_over_targets_only"}
    # Group-level diagnostics stay per-group: a decoy row still reports the stratum's evidence.
    assert owned_decoys["calibration_n_decoys"].eq(450).all()
    assert owned_decoys["calibration_n_anchor_decoys"].eq(150).all()
    assert owned_decoys["calibration_target_decoy_auc"].notna().all()


def test_sequence_and_output_columns_are_configurable():
    table = make_df().rename(columns={"Sequence": "resolved_seq"})

    result = ecdf_fdr(table, seq_col="resolved_seq", out_col="Q_psm")

    assert "Q_psm" in result and "Q" not in result
    assert result.loc[result["Decoy"].eq("T"), "Q_psm"].notna().all()
    assert result.loc[result["Decoy"].eq("D"), "Q_psm"].isna().all()


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_nonfinite_scores_are_rejected(score):
    table = make_df()
    table.loc[0, "Score"] = score

    with pytest.raises(ValueError, match="finite"):
        ecdf_fdr(table)


def test_decoy_pseudocount_is_scaled_before_annotation_fdr():
    rng = np.random.default_rng(0)
    rows = [
        *[("CDS", "T", score) for score in rng.normal(1, 1, 300)],
        *[("CDS", "T", score) for score in rng.normal(0, 1, 200)],
        *[("CDS", "D", score) for score in rng.normal(0, 1, 200)],
        *[("intronic", "T", score) for score in rng.normal(1, 1, 200)],
        *[("intronic", "T", score) for score in rng.normal(0, 1, 800)],
    ]
    table = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score"])
    table["Sequence"] = "P" * 10

    intronic = ecdf_fdr(table).loc[lambda frame: frame["Annotation"].eq("intronic")]

    assert intronic["calibration_valid"].all()
    assert intronic["pi_lower"].eq(0).all()
    assert not intronic["Q"].le(0.1).any()


def test_mixture_lower_bound_covers_dkw_consistent_categorical_mixture():
    rows = [
        *[("CDS", "T", 2.0)] * 200,
        *[("CDS", "D", 0.0)] * 50,
        *[("CDS", "D", 1.9)] * 50,
        *[("intronic", "T", 0.0)] * 2320,
        *[("intronic", "T", 1.9)] * 2500,
        *[("intronic", "T", 2.0)] * 5180,
    ]
    table = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score"])
    table["Sequence"] = "P" * 10

    intronic = ecdf_fdr(table).loc[lambda frame: frame["Annotation"].eq("intronic")]

    assert intronic["calibration_valid"].all()
    assert intronic["pi_lower"].le(0.5).all()


def _empirical_targets(count: int = 100, length: int = 9) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Sequence": ["P" * length] * count,
            "Score": [1.0] * count,
            "Annotation": ["IG"] * count,
            "Decoy": ["T"] * count,
        }
    )


def _empirical_null(count: int = 100, length: int = 9) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Sequence": ["P" * length] * count,
            "Score": [0.0] * count,
            "null_replicate": np.arange(count) % 200,
            "spec_idx": np.arange(count),
        }
    )


def test_empirical_replicate_fdr_scales_null_counts_and_bounds_the_rate():
    result = empirical_replicate_fdr(
        _empirical_targets(),
        _empirical_null(),
        replicate_count=200,
    )

    assert result["calibration_valid"].all()
    # The null all scores 0.0 and every target 1.0, so no null match reaches any target
    # threshold: the rate is bounded by the rule of three, not estimated at one match.
    assert result["calibration_reason"].eq("ok").all()
    assert result["Q"].to_list() == pytest.approx([_poisson_limit(0) / (200 * 100)] * 100)
    assert result["pi"].eq(0.995).all()


def test_empirical_replicate_fdr_calibrates_sparse_length_null():
    result = empirical_replicate_fdr(
        _empirical_targets(),
        _empirical_null(count=99),
        replicate_count=200,
    )

    assert result["calibration_valid"].all()
    assert result["Q"].to_list() == pytest.approx([_poisson_limit(0) / (200 * 100)] * 100)
    assert result["calibration_n_decoys"].eq(99).all()
    # The stratum's null matched somewhere, just never at a target score, so it is still `ok`.
    assert set(result["calibration_reason"]) == {"ok"}


def test_empirical_replicate_fdr_uses_inclusive_upper_score_tails():
    targets = _empirical_targets(count=3)
    targets["Score"] = [0.9, 0.8, 0.1]
    null = _empirical_null(count=32)
    null["Score"] = [*([0.85] * 2), *([0.1] * 30)]

    result = empirical_replicate_fdr(targets, null, replicate_count=100)

    # Tails are inclusive upward: 0.8 collects both 0.85 null matches, 0.1 collects all 32.
    assert result["Q"].to_list() == pytest.approx(
        [_poisson_limit(0) / 100, _poisson_limit(2) / (100 * 2), _poisson_limit(32) / (100 * 3)]
    )
    assert result["Q"].is_monotonic_increasing


def test_empirical_replicate_fdr_keeps_target_null_diagnostics_non_gating():
    targets = _empirical_targets(count=3)
    targets["Score"] = [1.0, 2.0, 3.0]
    null = _empirical_null(count=1)
    null["Score"] = [2.5]

    result = empirical_replicate_fdr(targets, null, replicate_count=1_000)

    assert result["calibration_target_decoy_auc"].eq(1 / 3).all()
    assert result["calibration_target_decoy_pvalue"].gt(0.01).all()
    assert result["calibration_valid"].all()
    # A poor AUC and a non-significant separation do not gate: the single null match at 2.5 is
    # bounded at one count over the two lower thresholds, and the loosest of the three wins the
    # monotone minimum.
    assert result["Q"].to_list() == pytest.approx([_poisson_limit(1) / (1_000 * 3)] * 3)


def test_empirical_replicate_fdr_calibrates_lengths_independently():
    targets = pd.concat(
        [_empirical_targets(length=9), _empirical_targets(length=10)],
        ignore_index=True,
    )
    null = _empirical_null(length=9)

    result = empirical_replicate_fdr(targets, null, replicate_count=200)

    assert result["calibration_valid"].all()
    by_length = result.groupby(result["Sequence"].str.len())["calibration_n_decoys"].first().to_dict()
    assert by_length == {9: 100, 10: 0}
    unmatched = result["Sequence"].str.len().eq(10)
    assert result.loc[unmatched, "Q"].to_list() == pytest.approx([_poisson_limit(0) / (200 * 100)] * 100)
    # Length 10 drew no null of its own, so its q-value rests on absence of evidence and says so.
    assert set(result.loc[unmatched, "calibration_reason"]) == {"ok_null_unobserved"}
    assert set(result.loc[~unmatched, "calibration_reason"]) == {"ok"}


def test_empirical_replicate_fdr_bounds_an_unmatched_null_at_the_rule_of_three():
    targets = _empirical_targets(count=1, length=16)
    null = _empirical_null().iloc[0:0]

    result = empirical_replicate_fdr(targets, null, replicate_count=1_000)

    assert result["calibration_valid"].all()
    # Zero null matches in 1,000 searches is evidence, but it bounds the rate at ln(1/alpha)/R
    # rather than the 1/R a Laplace correction would claim. This is the same rule of three the
    # genomic decoy tail uses, so the two pools make the same statement from the same evidence.
    rule_of_three = -math.log(NULL_TAIL_ALPHA) / 1_000
    assert result["Q"].to_list() == pytest.approx([rule_of_three])
    assert result["PEP"].to_list() == pytest.approx([rule_of_three])
    assert result["pi"].eq(1.0).all()
    assert result["pi_lower"].to_list() == pytest.approx([1.0 - rule_of_three])
    assert set(result["calibration_reason"]) == {"ok_null_unobserved"}


def test_empirical_replicate_fdr_q_does_not_rank_within_a_stratum():
    """The best and worst peptide in a length group get the same Q, so Q must not be read as a rank.

    The score belongs to the spectrum, not to the match, so it cannot separate a real match from
    a lucky one. 222 of 259 groups on the plasma cohort behave this way. Pinned so that adding a
    real match score has to update the published contract too.
    """
    targets = _empirical_targets(count=50)
    targets["Score"] = np.linspace(-5.0, 5.0, 50)
    null = _empirical_null().iloc[0:0]

    result = empirical_replicate_fdr(targets, null, replicate_count=1_000)

    best, worst = result["Score"].idxmax(), result["Score"].idxmin()
    assert result.loc[best, "Score"] > result.loc[worst, "Score"]
    assert result.loc[best, "Q"] == result.loc[worst, "Q"]
    assert (result["Q"] == result["Q"].iloc[0]).all()
    # The set-level statement is the one that survives: 50 accepted against the rule of three.
    assert float(result["Q"].iloc[0] * 50) == pytest.approx(-math.log(NULL_TAIL_ALPHA) / 1_000)


def test_empirical_replicate_fdr_matches_the_genomic_bound_on_no_evidence():
    """Both pools must price zero observed null evidence at the same rule of three."""
    airr = float(
        empirical_replicate_fdr(
            _empirical_targets(count=1, length=16),
            _empirical_null().iloc[0:0],
            replicate_count=1_000,
        )["Q"].iloc[0]
    )
    genomic = float(_binomial_upper_bound(np.array([0.0]), 1_000, NULL_TAIL_ALPHA)[0])

    # Two different exact constructions of the same idea. Clopper-Pearson over a finite pool of
    # 1,000 decoys gives `1 - alpha ** (1 / n)`; the Poisson limit over 1,000 whole searches
    # gives `-log(alpha) / n`, its infinite-pool limit. They agree to 0.15% at n = 1,000 and the
    # count-domain bound is the conservative one, which is the direction a bound may err in.
    assert airr == pytest.approx(-math.log(NULL_TAIL_ALPHA) / 1_000)
    assert genomic == pytest.approx(1.0 - NULL_TAIL_ALPHA ** (1 / 1_000))
    assert airr > genomic
    assert airr == pytest.approx(genomic, rel=2e-3)


def test_empirical_replicate_fdr_rejects_duplicate_spectrum_within_replicate():
    null = _empirical_null()
    null.loc[1, ["null_replicate", "spec_idx"]] = null.loc[
        0,
        ["null_replicate", "spec_idx"],
    ]

    with pytest.raises(ValueError, match="duplicate spectrum"):
        empirical_replicate_fdr(
            _empirical_targets(),
            null,
            replicate_count=200,
        )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("null_replicate", 0.5),
        ("null_replicate", 0.0),
        ("null_replicate", "0"),
        ("null_replicate", pd.NA),
        ("spec_idx", 1.5),
        ("spec_idx", pd.NA),
        ("spec_idx", True),
        ("spec_idx", np.iinfo(np.int64).max + 1),
    ],
)
def test_empirical_replicate_fdr_rejects_invalid_null_identifiers(column, value):
    null = _empirical_null()
    null[column] = null[column].astype("object")
    null.loc[0, column] = value

    with pytest.raises(ValueError, match=f"{column} values must be non-negative integers"):
        empirical_replicate_fdr(_empirical_targets(), null, replicate_count=1_000)


@pytest.mark.parametrize("column", ["null_replicate", "spec_idx"])
def test_empirical_replicate_fdr_rejects_uint64_identifier_overflow(column):
    null = _empirical_null()
    values = np.arange(len(null), dtype=np.uint64)
    values[0] = np.uint64(2**63)
    null[column] = values

    with pytest.raises(ValueError, match=f"{column} values must be non-negative integers"):
        empirical_replicate_fdr(_empirical_targets(), null, replicate_count=1_000)


def test_empirical_replicate_fdr_rejects_duplicate_exact_integer_identifiers():
    null = _empirical_null()
    null.loc[0, ["null_replicate", "spec_idx"]] = [0, 42]
    null.loc[1, ["null_replicate", "spec_idx"]] = [np.int64(0), np.int64(42)]

    with pytest.raises(ValueError, match="duplicate spectrum"):
        empirical_replicate_fdr(_empirical_targets(), null, replicate_count=1_000)


def test_empirical_replicate_fdr_enforces_replicate_upper_bound():
    null = _empirical_null()
    null["null_replicate"] = 999
    result = empirical_replicate_fdr(_empirical_targets(), null, replicate_count=1_000)
    assert result["calibration_valid"].all()

    null.loc[0, "null_replicate"] = 1_000
    with pytest.raises(ValueError, match="outside replicate_count"):
        empirical_replicate_fdr(_empirical_targets(), null, replicate_count=1_000)


def test_empirical_replicate_fdr_accepts_int64_maximum_spec_idx():
    null = _empirical_null()
    null.loc[0, "spec_idx"] = np.iinfo(np.int64).max

    result = empirical_replicate_fdr(_empirical_targets(), null, replicate_count=1_000)

    assert result["calibration_valid"].all()


def test_tail_and_local_counts_are_inclusive_upward_and_count_a_window():
    values = np.array([0.10, 0.80, 0.85, 0.85, 2.00])
    queries = np.array([0.85, 0.10])

    tail, local = _tail_and_local_counts(values, queries, 0.05)

    # 0.85 collects itself twice and the 2.00; its window also reaches the 0.80.
    assert tail.tolist() == [3, 5]
    assert local.tolist() == [3, 1]


def test_tail_and_local_counts_of_an_empty_sample_are_zero():
    """The replicate estimator's null may match nothing at a length, so counts must not divide."""
    tail, local = _tail_and_local_counts(np.empty(0, dtype=float), np.array([0.5, 1.5]), 0.05)

    assert tail.tolist() == [0, 0]
    assert local.tolist() == [0, 0]


def test_running_min_q_takes_the_smallest_fdr_of_any_accepting_threshold():
    """A threshold accepts everything at or above it, so a row inherits the best FDR below it."""
    scores = np.array([0.1, 0.4, 0.2, 0.3])
    fdr = np.array([0.50, 0.40, 0.10, 0.90])

    assert _running_min_q(scores, fdr).tolist() == [0.50, 0.10, 0.10, 0.10]


def test_running_min_q_keeps_tied_scores_in_input_order():
    scores = np.array([1.0, 1.0, 1.0])
    fdr = np.array([0.30, 0.10, 0.20])

    assert _running_min_q(scores, fdr).tolist() == [0.30, 0.10, 0.10]
