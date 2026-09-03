"""PXD006939 HLA-II binder + recovery panels: the multi-allelic analog of the CAPTAn figure.

pxd6939 is multi-allelic, so per-allele motif logos are not meaningful here (that view is reserved for the
HLA-I panels); this family instead shows, across the de novo models:

  - ``pxd6939_hla2_recall_vs_coverage``: peptide exact-recall vs confidence coverage (predictions sorted by
    native score, threshold swept), from ``eval_<model>_curve.csv`` -- a steep early rise means the model's
    score is informative;
  - ``pxd6939_hla2_model_table``: a CAPTAn-style per-model table -- %bind (fraction of the model's novel
    de-novo predictions that NetMHCIIpan-4.3 calls binders, %Rank_EL<=5, weighted across samples by novel
    count), rec (GT peptide exact recall), aa (GT AA recall), with the decoy %bind as a null floor;
  - ``pxd6939_hla2_curves_legend``: the shared model legend for both.

Plain matplotlib data figures. Runs on the login node.

``--deleaked`` redraws them on the strict MetaPTCM v0.8.3 construction-time holdout. Only the recall-side
numbers move; %bind is a property of the predictions, not of the ground-truth denominator.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_binder_curves
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_binder_curves --deleaked
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    DBL_W,
    MODEL_DISPLAY,
    apply_panel_style,
    draw_order,
    model_color,
    models_with_eval,
    save_legend_panel,
    save_tile,
)


def panel_models(*, deleaked: bool) -> list[str]:
    """Model keys scored on this benchmark variant, in panel order.

    Discovered rather than enumerated: a hard-coded list is what kept the baselines added later out of
    this panel long after their eval tables had been written. Called inline at each use site rather than
    bound to a local, which would push ``main`` over ruff's statement ceiling.

    Parameters
    ----------
    deleaked : bool
        Whether to select the train/test-deleaked ground truth.

    Returns
    -------
    list[str]
        Model keys with an ``eval_{model}_overall.csv`` table for the selected variant.
    """
    return models_with_eval("hla2_pxd6939", deleaked=deleaked)


app = typer.Typer(add_completion=False, help=__doc__)


def weighted_binder(key: str, binder_dir: str) -> tuple[float, float]:
    """Novel-prediction %bind (NetMHCIIpan) and decoy floor, weighted across samples by novel count.

    Returns ``(nan, nan)`` when the model has no binder table. %bind comes from a separate NetMHCIIpan
    campaign, not from inference, so a model can be fully scored for recall while having no binder
    measurement at all; the table then leaves that one cell blank rather than the panel failing to render
    or, worse, the model being dropped from every column.
    """
    path = f"{binder_dir}/binder_{key}.csv"
    if not os.path.exists(path):
        return float("nan"), float("nan")
    b = pd.read_csv(path)
    w = b["n_novel"].to_numpy(dtype=float)
    wsum = w.sum()
    bind = float(np.average(b["nmii_DNnovel_le5"], weights=w)) if wsum else np.nan
    decoy = float(np.average(b["nmii_decoy_le5"], weights=w)) if wsum else np.nan
    return bind, decoy


def overall(key: str, eval_dir: str) -> tuple[float, float]:
    """Peptide-exact and amino-acid recall for one model, read from its overall eval table."""
    o = pd.read_csv(f"{eval_dir}/eval_{key}_overall.csv").iloc[0]
    return float(o["peptide_exact_recall"]), float(o["aa_recall"])


def _curve_panel(keys: list[str], eval_dir: str, suffix: str) -> str:
    """Cumulative peptide exact recall against confidence coverage, one line per model.

    Parameters
    ----------
    keys : list[str]
        Model keys to draw, in canonical order.
    eval_dir : str
        Directory holding ``eval_{key}_curve.csv`` for the selected ground-truth variant.
    suffix : str
        Ground-truth variant suffix appended to the output basename.
    """
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.80))
    for key in draw_order(keys):
        c = pd.read_csv(f"{eval_dir}/eval_{key}_curve.csv")
        ax.plot(c["coverage"], c["pep_recall"], color=model_color(key))
    ax.set_xlabel("confidence coverage (fraction of spectra retained)")
    ax.set_ylabel("cumulative peptide exact recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(visible=True, alpha=0.3)
    ax.set_title("PXD006939 HLA-II — recall vs coverage")
    name = f"pxd6939_hla2_recall_vs_coverage{suffix}"
    save_tile(fig, name)
    plt.close(fig)
    return name


def _table_panel(rows: list[tuple[str, float, float, float]], floor: float, suffix: str) -> str:
    """Text-only panel: %bind, peptide recall and AA recall per model, best value in each rank column bold.

    Parameters
    ----------
    rows : list[tuple[str, float, float, float]]
        ``(model key, %bind, peptide exact recall, AA recall)`` in canonical order.
    floor : float
        Mean decoy %bind, the null floor the model %bind values must clear to mean anything.
    suffix : str
        Ground-truth variant suffix appended to the output basename.
    """
    # Row pitch and margins sized from the type rather than guessed; see the HLA-I twin.
    fig = plt.figure(figsize=(COL_W, 0.155 * len(rows) + 0.62))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xc = {"bind": 0.56, "rec": 0.76, "aa": 0.93}
    ax.text(
        0.5,
        0.97,
        "Per-model production & recovery",
        ha="center",
        va="top",
        fontsize=plot_settings.axes["title_size"],
        weight="bold",
    )
    for name, x in (("%bind", xc["bind"]), ("rec", xc["rec"]), ("aa", xc["aa"])):
        ax.text(x, 0.84, name, ha="center", va="center", fontsize=plot_settings.axes["label_size"], weight="bold")

    binds = np.array([r[1] for r in rows], dtype=float)
    recs = np.array([r[2] for r in rows], dtype=float)
    # nanargmax, not argmax: a model with no binder table carries NaN, and np.argmax returns the index of
    # the first NaN, which would bold an UNMEASURED model as the best binder producer.
    best_b = int(np.nanargmax(binds)) if not np.all(np.isnan(binds)) else -1
    best_r = int(np.nanargmax(recs)) if not np.all(np.isnan(recs)) else -1
    for i, (key, bind, rec, aa) in enumerate(rows):
        y = np.linspace(0.74, 0.16, len(rows))[i]
        # A line swatch, matching the legend: the curves no longer draw glyphs, so a marker chip here
        # would key a shape that appears nowhere else in the figure.
        ax.plot([0.02, 0.09], [y, y], color=model_color(key), linewidth=1.6, solid_capstyle="round")
        ax.text(0.11, y, MODEL_DISPLAY[key], ha="left", va="center")
        # An unmeasured %bind prints as a dash; "nan%" in a published panel reads as a real result.
        bind_text = "\u2013" if np.isnan(bind) else f"{bind:.0%}"
        ax.text(xc["bind"], y, bind_text, ha="center", va="center", weight="bold" if i == best_b else "normal")
        ax.text(xc["rec"], y, f"{rec:.0%}", ha="center", va="center", weight="bold" if i == best_r else "normal")
        ax.text(xc["aa"], y, f"{aa:.0%}", ha="center", va="center")
    # The decoy floor is a nanmean over the models that have a binder table; dash it rather than print
    # "nan%" should that campaign be missing entirely.
    floor_text = "\u2013" if np.isnan(floor) else f"{floor:.0%}"
    ax.text(
        0.5,
        0.02,
        f"%bind = novel de-novo preds, NetMHCIIpan\n%Rank_EL≤5 (decoy floor ≈ {floor_text})",
        ha="center",
        va="bottom",
        fontsize=plot_settings.font_sizes["small"],
        style="italic",
        color="#555555",
    )
    name = f"pxd6939_hla2_model_table{suffix}"
    save_tile(fig, name)
    plt.close(fig)
    return name


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the recall-vs-coverage curve panel, the per-model metric table and their shared legend."""
    _, eval_dir, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    # %bind counts how many of a model's novel predictions NetMHCIIpan calls binders: a property of the
    # predictions, not of the ground-truth denominator, so the binder tables stay on the full benchmark.
    binder_dir = BENCHMARKS["hla2_pxd6939"].eval_dir
    apply_panel_style()

    curve_keys = [k for k in panel_models(deleaked=deleaked) if os.path.exists(f"{eval_dir}/eval_{k}_curve.csv")]
    binders = {k: weighted_binder(k, binder_dir) for k in panel_models(deleaked=deleaked)}
    rows = [(k, binders[k][0], *overall(k, eval_dir)) for k in panel_models(deleaked=deleaked)]
    decoys = [v[1] for v in binders.values()]

    names = [
        _curve_panel(curve_keys, eval_dir, suffix),
        _table_panel(rows, float(np.nanmean(decoys)) if decoys else np.nan, suffix),
    ]
    # One legend for the whole family: repeating it on both panels is what forces a manual delete pass in
    # Illustrator. Canonical reading order, independent of the draw order that layers AlphaNovo last.
    # Twelve entries on one row measure ~9.3 in of legend: with bbox='tight' that inflates the page past
    # the double-column measure rather than clipping, so wrap at the width the other panel families use.
    ncol = min(len(curve_keys), max(2, int(DBL_W // 0.85)))
    names.append(save_legend_panel(curve_keys, f"pxd6939_hla2_curves_legend{suffix}", ncol=ncol).stem)
    for name in names:
        print(f"saved {name}.{{pdf,png}}")


if __name__ == "__main__":
    app()
