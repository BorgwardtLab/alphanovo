"""Class-II predictor robustness: does the de novo model ranking survive swapping NetMHCIIpan for MixMHC2pred?

Tile 1: per-(model, allele) binder fraction under NetMHCIIpan-4.3 vs MixMHC2pred-2.0 (independent
predictors); points on the diagonal = the two agree. Tile 2: a slope chart of per-model mean binder
fraction under each predictor — non-crossing lines mean the model ordering is preserved. Reads
``nmii_cores_mix.parquet`` and tiles the two views as separate single-column panels.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness
"""

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    apply_panel_style,
    model_color,
    save_tile,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
CORES = f"{IMMUNO}/pxd6939_bench/nmii_cores_mix.parquet"
NMII_RANK, MIX_RANK = 5.0, 5.0  # %Rank binder thresholds.

MODEL_KEYS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo", "rnova"]


def _binder_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Per (set, allele) binder fraction under each predictor."""
    rows = []
    for (set_name, allele), g in df.groupby(["set", "allele"]):
        nmii = g["rank_el"].dropna()
        mix = g["mix_rank"].dropna()
        if len(nmii) < 20 or len(mix) < 20:
            continue
        rows.append(
            {
                "set": set_name,
                "allele": allele,
                "nmii": (nmii <= NMII_RANK).mean() * 100,
                "mix": (mix <= MIX_RANK).mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def _scatter_tile(model_rates: pd.DataFrame, means: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))

    for model in MODEL_KEYS:
        sub = model_rates[model_rates["set"] == model]
        ax.scatter(sub["nmii"], sub["mix"], s=22, color=model_color(model), alpha=0.55, edgecolor="none")
    for model in MODEL_KEYS:
        ax.scatter(
            means.loc[model, "nmii"],
            means.loc[model, "mix"],
            s=140,
            color=model_color(model),
            edgecolor="white",
            linewidth=1.2,
            marker="D",
            zorder=5,
            label=MODEL_DISPLAY[model],
        )

    lim = max(model_rates["nmii"].max(), model_rates["mix"].max()) * 1.08
    ax.plot([0, lim], [0, lim], color="#999999", linewidth=1.0, linestyle="--", zorder=0)

    r_all, _ = pearsonr(model_rates["nmii"], model_rates["mix"])
    rho, _ = spearmanr(means["nmii"], means["mix"])

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("NetMHCIIpan-4.3  % binder (Rank_EL ≤ 5)")
    ax.set_ylabel("MixMHC2pred-2.0  % binder (Rank_best ≤ 5)")
    ax.set_title(f"Per-(model, allele) agreement\nPearson(points)={r_all:.2f}  Spearman(model order)={rho:.2f}")
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    save_tile(fig, "pxd6939_hla2_robustness_scatter")


def _slope_tile(means: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))

    order = means["nmii"].sort_values(ascending=False).index
    for model in order:
        y = [means.loc[model, "nmii"], means.loc[model, "mix"]]
        ax.plot([0, 1], y, marker="o", markersize=7, color=model_color(model), linewidth=2.0)
        ax.text(-0.04, y[0], MODEL_DISPLAY[model], ha="right", va="center", color=model_color(model))
        ax.text(1.04, y[1], f"{y[1]:.0f}%", ha="left", va="center", color=model_color(model))

    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["NetMHCIIpan", "MixMHC2pred"])
    ax.set_ylabel("mean % binder across DRB1 alleles")
    ax.set_title("Per-model mean binder rate\n(mid-pack ordering is predictor-dependent)")
    ax.spines["bottom"].set_visible(False)

    fig.tight_layout()
    save_tile(fig, "pxd6939_hla2_robustness_slope")


def main() -> None:
    apply_panel_style()
    df = pd.read_parquet(CORES)
    rates = _binder_rates(df)
    model_rates = rates[rates["set"].isin(MODEL_KEYS)]
    means = model_rates.groupby("set")[["nmii", "mix"]].mean()

    _scatter_tile(model_rates, means)
    _slope_tile(means)


if __name__ == "__main__":
    main()
