"""PXD006939 HLA-I benchmark panels (no logos): recall-vs-coverage curves and per-model %bind/rec/aa.

The class-I analog of hla_2/make_pxd6939_binder_curves.py, emitted as standalone panels for hand assembly:

  - ``pxd6939_hla1_recall_vs_coverage``: cumulative peptide exact recall vs confidence coverage
    (``eval_<model>_curve.csv``);
  - ``pxd6939_hla1_model_table``: per-model table -- %bind (fraction of each model's unique GT-labeled-spectrum
    predictions that NetMHCpan-4.2 calls binders, best %Rank_EL<=2 over the sample's HLA-A/B/C; weighted
    across samples by scored count, from ``binder_<model>.csv``), rec (GT peptide exact recall), aa (GT AA
    recall). Models are whichever ones the benchmark actually scored (``models_with_eval``); the %bind
    cell of a model NetMHCpan never ran on is an en dash, not a fabricated zero;
  - ``pxd6939_hla1_curves_legend``: the shared model legend for both.

Plain matplotlib data figures. Login-node.

``--deleaked`` renders on the strict MetaPTCM v0.8.3 construction-time holdout. Both eval tables and the
output basenames follow the selected variant; ``binder_<model>.csv`` does not, because a de novo binder
fraction is a property of the model's own predictions and has no ground-truth denominator.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_figure
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_figure --deleaked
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
    MODEL_DISPLAY,
    apply_panel_style,
    draw_order,
    model_color,
    models_with_eval,
    save_legend_panel,
    save_tile,
)


def panel_models(*, deleaked: bool) -> list[str]:
    """Model keys with a scored eval table for this benchmark variant, in canonical panel order.

    Parameters
    ----------
    deleaked : bool
        Select the train/test-deleaked variant rather than the full search truth.
    """
    return models_with_eval("hla1_pxd6939", deleaked=deleaked)


def dash_pct(value: float) -> str:
    """Percentage cell, or an en dash when the model has no measurement for that column.

    ``f"{nan:.0%}"`` renders the literal ``nan%`` into the figure, which a reader takes as a result.

    Parameters
    ----------
    value : float
        Fraction in ``[0, 1]``, or NaN when unmeasured.
    """
    return "\u2013" if np.isnan(value) else f"{value:.0%}"


app = typer.Typer(add_completion=False, help=__doc__)


def pct_bind(key: str) -> float:
    """Sample-weighted fraction of one model's unique GT-labelled predictions NetMHCpan-4.2 calls binders.

    NaN when the model has no ``binder_<key>.csv``. %bind comes from a separate NetMHCpan campaign, not
    from inference, so a model can be fully scored on recall while never having been submitted for binder
    prediction; that blanks one cell instead of dropping the model from every column.

    Parameters
    ----------
    key : str
        Model key.
    """
    # A de novo binder fraction is computed on the model's own predictions and carries no ground-truth
    # denominator, so deleaking the GT cannot move it: always the full bench directory, never the variant.
    path = f"{BENCHMARKS['hla1_pxd6939'].eval_dir}/binder_{key}.csv"
    if not os.path.exists(path):
        return np.nan
    b = pd.read_csv(path)
    w = b["n_scored"].to_numpy(dtype=float)
    return float(np.average(b["frac_bind"], weights=w)) if w.sum() else np.nan


def overall(key: str, eval_dir: str) -> tuple[float, float]:
    """``(peptide exact recall, AA recall)`` of one model, from its overall eval table.

    Parameters
    ----------
    key : str
        Model key.
    eval_dir : str
        Directory holding ``eval_{key}_overall.csv`` for the selected ground-truth variant.
    """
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
    ax.set_title("PXD006939 HLA-I — recall vs coverage")
    name = f"pxd6939_hla1_recall_vs_coverage{suffix}"
    save_tile(fig, name)
    plt.close(fig)
    return name


def _table_panel(rows: list[tuple[str, float, float, float]], suffix: str) -> str:
    """Text-only panel: %bind, peptide recall and AA recall per model, best value in each rank column bold.

    Parameters
    ----------
    rows : list[tuple[str, float, float, float]]
        ``(model key, %bind, peptide exact recall, AA recall)`` in canonical order.
    suffix : str
        Ground-truth variant suffix appended to the output basename.
    """
    # Row pitch and margins are sized from the type, not guessed: at 6-7 pt a 0.155 in pitch keeps the
    # baseline gap even while dropping the panel from a near-square 88x85 mm to a table-shaped tile.
    fig = plt.figure(figsize=(COL_W, 0.155 * len(rows) + 0.62))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xc = {"bind": 0.56, "rec": 0.76, "aa": 0.93}
    ax.text(
        0.5,
        0.97,
        "Per-model binder production & recovery",
        ha="center",
        va="top",
        fontsize=plot_settings.axes["title_size"],
        weight="bold",
    )
    for name, x in (("%bind", xc["bind"]), ("rec", xc["rec"]), ("aa", xc["aa"])):
        ax.text(x, 0.84, name, ha="center", va="center", fontsize=plot_settings.axes["label_size"], weight="bold")

    # argmax over an array holding NaN returns the first NaN's index, which bolds a model that has no
    # measurement at all as the column's best.
    binds, recs = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    best_b = int(np.nanargmax(binds)) if not np.all(np.isnan(binds)) else -1
    best_r = int(np.nanargmax(recs)) if not np.all(np.isnan(recs)) else -1
    for i, (key, bind, rec, aa) in enumerate(rows):
        y = np.linspace(0.74, 0.16, len(rows))[i]
        # A line swatch, matching the legend: the curves no longer draw glyphs, so a marker chip here
        # would key a shape that appears nowhere else in the figure.
        ax.plot([0.02, 0.09], [y, y], color=model_color(key), linewidth=1.6, solid_capstyle="round")
        ax.text(0.11, y, MODEL_DISPLAY[key], ha="left", va="center")
        ax.text(xc["bind"], y, dash_pct(bind), ha="center", va="center", weight="bold" if i == best_b else "normal")
        ax.text(xc["rec"], y, dash_pct(rec), ha="center", va="center", weight="bold" if i == best_r else "normal")
        ax.text(xc["aa"], y, dash_pct(aa), ha="center", va="center")
    ax.text(
        0.5,
        0.02,
        "%bind = unique GT-labeled preds, NetMHCpan-4.2\n%Rank_EL≤2 (best over A/B/C)",
        ha="center",
        va="bottom",
        fontsize=plot_settings.font_sizes["small"],
        style="italic",
        color="#555555",
    )
    name = f"pxd6939_hla1_model_table{suffix}"
    save_tile(fig, name)
    plt.close(fig)
    return name


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the recall-vs-coverage curve panel, the per-model metric table and their shared legend."""
    _, eval_dir, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    apply_panel_style()

    curve_keys = [k for k in panel_models(deleaked=deleaked) if os.path.exists(f"{eval_dir}/eval_{k}_curve.csv")]
    # models_with_eval already gates on eval_<k>_overall.csv, so every key here has a recall row; only
    # %bind can be absent, and pct_bind returns NaN for it rather than raising.
    rows = [(k, pct_bind(k), *overall(k, eval_dir)) for k in panel_models(deleaked=deleaked)]

    names = [_curve_panel(curve_keys, eval_dir, suffix), _table_panel(rows, suffix)]
    # One legend for the whole family: repeating it on both panels is what forces a manual delete pass in
    # Illustrator. Canonical reading order, independent of the draw order that layers AlphaNovo last.
    names.append(save_legend_panel(curve_keys, f"pxd6939_hla1_curves_legend{suffix}").stem)
    for name in names:
        print(f"saved {name}.{{pdf,png}}")


if __name__ == "__main__":
    app()
