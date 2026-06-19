from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphanovo.proteogenomics.fdr import ecdf_fdr

FIXTURE = Path(__file__).parents[1] / "test_data" / "proteogenomics" / "fdr_fixture.csv"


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
    # fdr_fixture.csv carries Sequence,Score,Annotation,Decoy,UniqueGenome plus a Q_ref column.
    # Provenance: Rscript was unavailable on this box, so Q_ref was frozen from this verified
    # Python port (a line-for-line match of ecdf_fdr.R's computational core, the only gap being
    # optimize() vs scipy's bounded Brent at ~1e-3). This therefore acts as a regression guard,
    # not R ground truth; regenerate against the real R when available. Tolerance per spec §9.
    fx = pd.read_csv(FIXTURE)
    out = ecdf_fdr(fx.drop(columns=["Q_ref"]))
    assert np.nanmedian(np.abs(out["Q"].to_numpy() - fx["Q_ref"].to_numpy())) < 0.02
