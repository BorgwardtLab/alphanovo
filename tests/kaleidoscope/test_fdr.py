from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kaleidoscope.fdr as fdr_module
from kaleidoscope.fdr import ecdf_fdr

FIXTURE = Path(__file__).parent / "test_data" / "fdr_fixture.csv"


def make_df(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    # CDS targets: high scores; CDS decoys: low scores; a cryptic mixed stratum.
    # All same length (UniqueGenome="All", Len=10) so the single group is valid (>=100/>=100).
    for _ in range(300):
        rows.append(("CDS", "T", float(rng.beta(8, 2))))
    for _ in range(300):
        rows.append(("CDS", "D", float(rng.beta(2, 8))))
    for _ in range(200):
        rows.append(("intronic", "T", float(rng.beta(3, 3))))
    df = pd.DataFrame(rows, columns=["Annotation", "Decoy", "Score"])
    df["UniqueGenome"] = "All"
    df["Sequence"] = ["P" * 10 for _ in range(len(df))]  # Len == 10 for every row
    return df


@pytest.mark.parametrize(
    ("scores", "queries"),
    [
        (
            np.array([0.1, 0.2, 0.2, 0.5, np.nan]),
            np.array([0.0, 0.2, 0.25, 0.5, np.nan]),
        ),
        (np.array([], dtype=float), np.array([0.2, 0.5, np.nan])),
    ],
)
def test_sorted_tail_and_local_mass_match_pairwise_formulas(scores, queries):
    eps = 0.05
    if len(scores):
        expected_tail = np.array([np.mean(scores >= score) for score in queries])
        expected_mass = np.array([np.mean(np.abs(scores - score) <= eps) for score in queries])
    else:
        expected_tail = np.zeros_like(queries)
        expected_mass = np.zeros_like(queries)

    tail, mass = fdr_module._tail_and_local_mass(scores, queries, eps)

    np.testing.assert_array_equal(tail, expected_tail)
    np.testing.assert_array_equal(mass, expected_mass)


def test_adds_q_pi_pep_columns():
    out = ecdf_fdr(make_df())
    assert {"pi", "PEP", "Q"} <= set(out.columns)


def test_q_monotone_nonincreasing_with_score():
    out = ecdf_fdr(make_df())
    sub = out[out["Annotation"] == "intronic"].sort_values("Score")
    q = sub["Q"].to_numpy()
    assert np.all(np.diff(q[::-1]) >= -1e-9)


def test_pi_between_zero_and_one():
    out = ecdf_fdr(make_df())
    assert ((out["pi"] >= 0) & (out["pi"] <= 1)).all()


def test_raises_when_no_valid_group():
    # <100 targets/decoys anywhere -> R's stop(); we raise rather than emit silent NaN.
    df = make_df().head(50)
    with pytest.raises(ValueError, match="valid"):
        ecdf_fdr(df)


def test_seq_col_and_out_col_are_configurable():
    df = make_df().rename(columns={"Sequence": "resolved_seq"})
    out = ecdf_fdr(df, seq_col="resolved_seq", out_col="Q_realization")
    assert "Q_realization" in out.columns and "Q" not in out.columns
    # length stratum now comes from resolved_seq (all length 10 here) -> still a valid group
    assert out["Q_realization"].notna().any()


def test_default_signature_unchanged():
    # regression: defaults must equal the pre-change behavior (group by Sequence, output "Q")
    out = ecdf_fdr(make_df())
    assert {"pi", "PEP", "Q"} <= set(out.columns)
    assert "Q_realization" not in out.columns


def test_numeric_parity_with_r_fixture():
    # Q_ref was independently verified against Peptide-PRISM's upstream ecdf_fdr.R:
    # https://github.com/erhard-lab/gedi/blob/367c23381ba2ad5efd8c47f8347e2e73ef4d88a6/Gedi/src/resources/ecdf_fdr.R
    fx = pd.read_csv(FIXTURE)
    out = ecdf_fdr(fx.drop(columns=["Q_ref"]))
    np.testing.assert_allclose(
        out["Q"].to_numpy(),
        fx["Q_ref"].to_numpy(),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
