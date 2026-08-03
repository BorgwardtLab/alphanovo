import numpy as np
import pandas as pd
import pytest

from kaleidoscope.fdr import ecdf_fdr, empirical_replicate_fdr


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
    } <= set(result.columns)
    assert result["calibration_valid"].all()
    assert set(result["calibration_reason"]) == {"ok"}
    assert (result["Q"] > 0).all()
    assert (result["Q"] <= 1).all()
    assert result["Score"].min() < 0


def test_q_is_nonincreasing_as_score_increases():
    result = ecdf_fdr(make_df())
    ordered = result.loc[result["Annotation"].eq("intronic")].sort_values("Score")

    assert np.all(np.diff(ordered["Q"].to_numpy()) <= 1e-12)


def test_sparse_group_fails_closed_without_neighbor_borrowing():
    valid = make_df()
    sparse = valid.head(40).assign(Sequence="P" * 9)

    result = ecdf_fdr(pd.concat([valid, sparse], ignore_index=True))
    sparse_result = result.loc[result["Sequence"].str.len().eq(9)]

    assert not sparse_result["calibration_valid"].any()
    assert sparse_result["Q"].isna().all()
    assert set(sparse_result["calibration_reason"]) == {"fewer_than_100_anchor_targets"}
    assert result.loc[result["Sequence"].str.len().eq(10), "calibration_valid"].all()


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

    assert coding["calibration_valid"].all()
    assert not intronic["calibration_valid"].any()
    assert intronic["Q"].isna().all()
    assert set(intronic["calibration_reason"]) == {"annotation_mixture_misfit"}
    assert intronic["calibration_gof_distance"].iloc[0] > intronic["calibration_gof_bound"].iloc[0]


def test_missing_anchor_decoys_fail_closed() -> None:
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

    assert not result["calibration_valid"].any()
    assert result["Q"].isna().all()
    assert set(result["calibration_reason"]) == {"no_anchor_decoys"}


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

        assert result["calibration_valid"].all()
        assert len(selected) > 1000
        observed_fdp.append(float(selected["is_false"].mean()))

    assert max(observed_fdp) <= 0.1


def test_sequence_and_output_columns_are_configurable():
    table = make_df().rename(columns={"Sequence": "resolved_seq"})

    result = ecdf_fdr(table, seq_col="resolved_seq", out_col="Q_psm")

    assert "Q_psm" in result and "Q" not in result
    assert result["Q_psm"].notna().all()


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


def test_empirical_replicate_fdr_scales_null_counts_and_adds_finite_correction():
    result = empirical_replicate_fdr(
        _empirical_targets(),
        _empirical_null(),
        replicate_count=200,
    )

    assert result["calibration_valid"].all()
    assert result["calibration_reason"].eq("ok").all()
    assert result["Q"].eq(1 / (200 * 100)).all()
    assert result["pi"].eq(0.995).all()


def test_empirical_replicate_fdr_calibrates_sparse_length_null():
    result = empirical_replicate_fdr(
        _empirical_targets(),
        _empirical_null(count=99),
        replicate_count=200,
    )

    assert result["calibration_valid"].all()
    assert result["Q"].eq(1 / (200 * 100)).all()
    assert result["calibration_n_decoys"].eq(99).all()
    assert set(result["calibration_reason"]) == {"ok"}


def test_empirical_replicate_fdr_uses_inclusive_upper_score_tails():
    targets = _empirical_targets(count=3)
    targets["Score"] = [0.9, 0.8, 0.1]
    null = _empirical_null(count=32)
    null["Score"] = [*([0.85] * 2), *([0.1] * 30)]

    result = empirical_replicate_fdr(targets, null, replicate_count=100)

    assert result["Q"].to_list() == pytest.approx([0.01, 0.015, 0.11])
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
    assert result["Q"].to_list() == pytest.approx([2 / 3_000] * 3)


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
    assert result.loc[result["Sequence"].str.len().eq(10), "Q"].eq(1 / (200 * 100)).all()


def test_empirical_replicate_fdr_uses_zero_null_matches_as_evidence():
    targets = _empirical_targets(count=1, length=16)
    null = _empirical_null().iloc[0:0]

    result = empirical_replicate_fdr(targets, null, replicate_count=1_000)

    assert result["calibration_valid"].all()
    assert result["Q"].eq(0.001).all()
    assert result["PEP"].eq(0.001).all()
    assert result["pi"].eq(1.0).all()
    assert result["pi_lower"].eq(0.999).all()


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
