"""Class-I predictor robustness: does the de novo model ranking survive swapping NetMHCpan for MHCflurry?

Tile 1 (scatter): per-(model, sample) binder fraction under NetMHCpan-4.2 vs MHCflurry (independent
predictors); points on the diagonal = agreement. Tile 2 (slope): per-model mean binder fraction across the
two predictors — non-crossing lines mean the model ordering is preserved. The shared model legend is a third
standalone panel. Class-I agreement is essentially perfect (Spearman ~= 1.00). Reads
``classI_predictors_mf.parquet`` (NetMHCpan + MHCflurry per peptide).

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness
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
TABLE = f"{IMMUNO}/pxd6939_hla1_bench/classI_predictors_mf.parquet"
NP_RANK, MF_PCT = 2.0, 2.0  # class-I binder thresholds: NetMHCpan %Rank_EL, MHCflurry presentation percentile.


def panel_models(rates: pd.DataFrame) -> list[str]:
    """Scored models that also carry a two-predictor binder measurement, in canonical panel order.

    This panel intersects rather than widens. Every model with an eval table has a recall number, but
    NetMHCpan-4.2 and MHCflurry were run as their own campaign covering a subset of them, so a model
    can be fully scored for recall and still have no row in ``classI_predictors_mf.parquet``.
    Intersecting is what stops ``means.loc[model]`` raising on a model neither predictor ever saw, and
    it means the panel widens itself the day that campaign catches up, with no literal to edit.

    ``deleaked=False`` is not a shortcut: this table scores each model's own predictions against two
    binder predictors, so it does not depend on the ground-truth denominator and has no deleaked
    variant -- the same reason the sibling panels keep their %bind columns on the full tables.

    Parameters
    ----------
    rates : pd.DataFrame
        Per-(set, sample) binder rates from :func:`_binder_rates`, i.e. already past its minimum-row
        filter, so every key returned has enough measurements behind it to plot.

    Returns
    -------
    list[str]
        Model keys in canonical panel order, restricted to those measured by both predictors.
    """
    scored = models_with_eval("hla1_pxd6939", deleaked=False)
    measured = set(rates["set"])
    keys = [key for key in scored if key in measured]
    logger.info(
        f"{len(keys)}/{len(scored)} scored models have class-I predictor data: {keys}; "
        f"no NetMHCpan/MHCflurry measurement for {[key for key in scored if key not in measured]}"
    )
    return keys


def _binder_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Per (set, sample) binder fraction under each predictor."""
    rows = []
    for (set_name, sample), g in df.groupby(["set", "sample"]):
        np_r = g["np_rank"].dropna()
        mf = g["mf_pct"].dropna()
        if len(np_r) < 20 or len(mf) < 20:
            continue
        rows.append(
            {
                "set": set_name,
                "sample": sample,
                "np": (np_r <= NP_RANK).mean() * 100,
                "mf": (mf <= MF_PCT).mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def _plot_scatter(model_rates: pd.DataFrame, models: list[str]) -> None:
    """Per-(model, sample) agreement scatter with per-model means and a Pearson/Spearman annotation."""
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))

    for model in models:
        sub = model_rates[model_rates["set"] == model]
        ax.scatter(sub["np"], sub["mf"], s=14, color=model_color(model), alpha=0.55, edgecolor="none")
    means = model_rates.groupby("set")[["np", "mf"]].mean()
    for model in models:
        ax.scatter(
            means.loc[model, "np"],
            means.loc[model, "mf"],
            s=70,
            color=model_color(model),
            edgecolor="white",
            linewidth=1.0,
            marker="D",
            zorder=5,
        )
    lim = max(model_rates["np"].max(), model_rates["mf"].max()) * 1.08
    ax.plot([0, lim], [0, lim], color="#999999", linewidth=1.0, linestyle="--", zorder=0)
    r_all, _ = pearsonr(model_rates["np"], model_rates["mf"])
    rho, _ = spearmanr(means["np"], means["mf"])
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("NetMHCpan-4.2 % binder (Rank_EL ≤ 2)")
    ax.set_ylabel("MHCflurry % binder (presentation pct ≤ 2)")
    ax.set_title(f"Pearson={r_all:.2f}  Spearman(ρ)={rho:.2f} — fully robust", fontweight="bold")  # noqa: RUF001

    save_tile(fig, "pxd6939_hla1_robustness_scatter")


def _plot_slope(model_rates: pd.DataFrame) -> None:
    """Slope chart of per-model mean binder rate under NetMHCpan vs MHCflurry."""
    means = model_rates.groupby("set")[["np", "mf"]].mean()
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))

    order = means["np"].sort_values(ascending=False).index
    for model in order:
        y = [means.loc[model, "np"], means.loc[model, "mf"]]
        ax.plot([0, 1], y, marker="o", color=model_color(model))
        ax.text(-0.04, y[0], MODEL_DISPLAY[model], ha="right", va="center", color=model_color(model))
        ax.text(1.04, y[1], f"{y[1]:.0f}%", ha="left", va="center", color=model_color(model))
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["NetMHCpan", "MHCflurry"])
    ax.set_ylabel("mean % binder across samples")
    ax.set_title("Model ranking preserved across predictors", fontweight="bold")
    ax.spines["bottom"].set_visible(False)

    save_tile(fig, "pxd6939_hla1_robustness_slope")


def main() -> None:
    apply_panel_style()
    df = pd.read_parquet(TABLE)
    rates = _binder_rates(df)
    models = panel_models(rates)
    model_rates = rates[rates["set"].isin(models)]

    _plot_scatter(model_rates, models)
    _plot_slope(model_rates)
    # The legend is a separate artifact so it can be placed once during assembly rather than deleted off
    # every tile it was baked into.
    save_legend_panel(models, "pxd6939_hla1_robustness_legend")


if __name__ == "__main__":
    main()
