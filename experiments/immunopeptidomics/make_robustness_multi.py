"""Multi-predictor robustness: is the de novo model ranking stable across ALL binding predictors?

For each class, per predictor, computes each model's mean binder rate across alleles/samples, then renders
two panel tiles: (1) a ranking-stability parallel-coordinates plot (models ranked 1..N under each predictor;
flat lines = ranking preserved), and (2) a predictor-agreement matrix (Spearman of the per-model binder-rate
ordering between every pair of predictors). Reads the assembled ``classI_all.parquet`` / ``nmii_cores_all.parquet``.

    uv run python -m experiments.immunopeptidomics.make_robustness_multi
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    apply_panel_style,
    model_color,
    save_tile,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
MODELS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo", "rnova"]

# (display name, column, threshold, direction) — direction "le" = binder if score<=thr, "ge" = score>=thr.
CLASS_I = {
    "table": f"{IMMUNO}/pxd6939_hla1_bench/classI_all.parquet",
    "key": "sample",
    "prefix": "pxd6939_hla1_multi",
    "title": "PXD006939 HLA-I",
    "predictors": [
        ("NetMHCpan-EL", "np_rank", 2.0, "le"),
        ("NetMHCpan-BA", "np_ba_rank", 2.0, "le"),
        ("MHCflurry", "mf_pct", 2.0, "le"),
        ("MixMHCpred", "mixmhcpred_rank", 2.0, "le"),
        ("BigMHC", "bigmhc_el", 0.5, "ge"),
        ("MHCnuggets", "mhcnuggets_ic50", 500.0, "le"),
        ("AlphaPeptDeep-HLA", "peptdeep_prob", 0.5, "ge"),  # AlphaPeptDeep HLA1 classifier (IEDB-trained)
    ],
}
CLASS_II = {
    "table": f"{IMMUNO}/pxd6939_bench/nmii_cores_all.parquet",
    "key": "allele",
    "prefix": "pxd6939_hla2_multi",
    "title": "PXD006939 HLA-II",
    "predictors": [
        ("NetMHCIIpan-EL", "rank_el", 5.0, "le"),
        ("NetMHCIIpan-BA", "rank_ba", 10.0, "le"),
        ("MixMHC2pred", "mix_rank", 5.0, "le"),
        ("MHCnuggets", "mhcnuggets_ic50", 500.0, "le"),
    ],
}


def _binder(series: pd.Series, thr: float, direction: str) -> pd.Series:
    return series <= thr if direction == "le" else series >= thr


def _rate_matrix(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-model (rows) mean binder rate under each predictor (cols), averaged over the key groups."""
    key = cfg["key"]
    cols = {}
    for name, col, thr, direction in cfg["predictors"]:
        if col not in df.columns:
            continue
        sub = df[df["set"].isin(MODELS) & df[col].notna()].copy()
        sub["is_binder"] = _binder(sub[col], thr, direction)
        per_group = sub.groupby(["set", key])["is_binder"].mean() * 100
        cols[name] = per_group.groupby("set").mean()
    return pd.DataFrame(cols).reindex(MODELS)


def _ranking_tile(mat: pd.DataFrame, cfg: dict) -> None:
    """Parallel coordinates of model rank (1=best) under each predictor."""
    ranks = mat.rank(ascending=False, method="min")  # rank 1 = highest binder rate
    fig, ax = plt.subplots(figsize=(COL_W * 1.5, COL_W))
    xs = range(len(mat.columns))
    for model in MODELS:
        if model not in ranks.index:
            continue
        ax.plot(
            xs,
            ranks.loc[model].to_numpy(),
            marker="o",
            markersize=4,
            color=model_color(model),
            linewidth=1.6,
            label=MODEL_DISPLAY[model],
        )
    ax.set_xticks(list(xs))
    ax.set_xticklabels(mat.columns, rotation=35, ha="right")
    ax.set_yticks(range(1, len(MODELS) + 1))
    ax.invert_yaxis()  # rank 1 at top
    ax.set_ylabel("model rank (1 = most binders)")
    ax.set_title(f"{cfg['title']}: de novo ranking across predictors")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    save_tile(fig, cfg["prefix"] + "_ranking")


def _agreement_tile(mat: pd.DataFrame, cfg: dict) -> None:
    """Spearman agreement of the per-model binder-rate ordering between predictors."""
    preds = list(mat.columns)
    n = len(preds)
    rho = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            rho[i, j], _ = spearmanr(mat[preds[i]], mat[preds[j]])
    fig, ax = plt.subplots(figsize=(COL_W * 1.3, COL_W * 1.3))
    im = ax.imshow(rho, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(preds, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(preds, fontsize=6)
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{rho[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color="black" if abs(rho[i, j]) < 0.6 else "white",
            )
    ax.set_title(f"{cfg['title']}: predictor agreement (Spearman)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_tile(fig, cfg["prefix"] + "_agreement")


def main() -> None:
    apply_panel_style()
    for cfg in (CLASS_I, CLASS_II):
        df = pd.read_parquet(cfg["table"])
        mat = _rate_matrix(df, cfg)
        print(f"{cfg['title']} binder-rate matrix (%):\n{mat.round(1).to_string()}", flush=True)
        _ranking_tile(mat, cfg)
        _agreement_tile(mat, cfg)


if __name__ == "__main__":
    main()
