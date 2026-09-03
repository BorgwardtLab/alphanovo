"""Class-II predictor robustness: does the de novo model ranking survive swapping NetMHCIIpan for MixMHC2pred?

Tile 1: per-(model, allele) binder fraction under NetMHCIIpan-4.3 vs MixMHC2pred-2.0 (independent
predictors); points on the diagonal = the two agree. Tile 2: a slope chart of per-model mean binder
fraction under each predictor — non-crossing lines mean the model ordering is preserved. The shared model
legend is a third standalone panel. Reads ``nmii_cores_mix.parquet`` and tiles the views as separate
single-column panels.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness
"""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from scipy.stats import pearsonr, spearmanr

from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    apply_panel_style,
    model_color,
    models_with_eval,
    save_legend_panel,
    save_tile,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
CORES = f"{IMMUNO}/pxd6939_bench/nmii_cores_mix.parquet"
NMII_RANK, MIX_RANK = 5.0, 5.0  # %Rank binder thresholds.


def panel_models(rates: pd.DataFrame) -> list[str]:
    """Scored models that also carry a two-predictor binder measurement, in canonical panel order.

    This panel intersects rather than widens. Every model with an eval table has a recall number, but
    NetMHCIIpan-4.3 and MixMHC2pred-2.0 were run as their own campaign covering a subset of them, so a
    model can be fully scored for recall and still have no row in ``nmii_cores_mix.parquet``.
    Intersecting is what stops ``means.loc[model]`` raising on a model neither predictor ever saw, and
    it means the panel widens itself the day that campaign catches up, with no literal to edit. It
    also corrects the reverse error: base InstaNovo has MixMHC2pred cores here and was simply absent
    from the hand-written list, so reading the table back adds it.

    ``deleaked=False`` is not a shortcut: this table scores each model's own predictions against two
    binder predictors, so it does not depend on the ground-truth denominator and has no deleaked
    variant -- the same reason the sibling panels keep their %bind columns on the full tables.

    Parameters
    ----------
    rates : pd.DataFrame
        Per-(set, allele) binder rates from :func:`_binder_rates`, i.e. already past its minimum-row
        filter, so every key returned has enough measurements behind it to plot.

    Returns
    -------
    list[str]
        Model keys in canonical panel order, restricted to those measured by both predictors.
    """
    scored = models_with_eval("hla2_pxd6939", deleaked=False)
    measured = set(rates["set"])
    keys = [key for key in scored if key in measured]
    logger.info(
        f"{len(keys)}/{len(scored)} scored models have class-II predictor data: {keys}; "
        f"no NetMHCIIpan/MixMHC2pred measurement for {[key for key in scored if key not in measured]}"
    )
    return keys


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


def _scatter_tile(model_rates: pd.DataFrame, means: pd.DataFrame, models: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))

    for model in models:
        sub = model_rates[model_rates["set"] == model]
        ax.scatter(sub["nmii"], sub["mix"], s=22, color=model_color(model), alpha=0.55, edgecolor="none")
    for model in models:
        ax.scatter(
            means.loc[model, "nmii"],
            means.loc[model, "mix"],
            s=140,
            color=model_color(model),
            edgecolor="white",
            linewidth=1.2,
            marker="D",
            zorder=5,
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
    models = panel_models(rates)
    model_rates = rates[rates["set"].isin(models)]
    means = model_rates.groupby("set")[["nmii", "mix"]].mean()

    _scatter_tile(model_rates, means, models)
    _slope_tile(means)
    # The legend is a separate artifact so it can be placed once during assembly rather than deleted off
    # every tile it was baked into.
    save_legend_panel(models, "pxd6939_hla2_robustness_legend")


if __name__ == "__main__":
    main()
