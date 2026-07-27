"""PXD006939 HLA-I de novo peptide recall and precision as a function of peptide length.

The class-I analogue of ``hla_2/make_pxd6939_length_recall.py``. Class-I ligands occupy a narrow 8-11mer
window, so the class-II length bins (``<=12``/``13-15``/…) collapse every peptide into a single bucket and
the committed ``eval_{model}_per_length.csv`` tables are degenerate (one ``<=12`` row). This script
therefore recomputes the metrics per *exact* peptide length straight from the ground truth and each
model's predictions, rather than reading those tables.

Recall is ``exact / n_labeled`` (a spectrum the model skipped counts as a miss). Precision is
``exact / n_predicted``. Both are keyed on the ground-truth peptide length, so the panels share an x-axis
and a denominator population; they separate only for models that decline to predict on some spectra.

Matching follows ``shared/eval_model.py``: I/L-merged, modifications stripped, top beam only, and the
labelled set restricted to raw files the model actually produced predictions for.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared import eval as ev
from experiments.immunopeptidomics.shared.panel_style import (
    DBL_W,
    MODEL_DISPLAY,
    PANELS_DIR,
    apply_panel_style,
    model_color,
    model_marker,
    panel_letter,
)
from experiments.immunopeptidomics.shared.search_recovery import draw_recovery, load_recovery

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"

MODEL_PRED_DIRS = {
    "alphanovo": f"{BENCH}/predictions",
    "instanovoplus": f"{BENCH}/predictions_instanovoplus",
    "casanovo": f"{BENCH}/predictions_casanovo",
    "modanovo": f"{BENCH}/predictions_modanovo",
    "primenovo": f"{BENCH}/predictions_primenovo",
    "rnova": f"{BENCH}/predictions/rnova",
}

app = typer.Typer(add_completion=False, help=__doc__)


def _labels() -> pd.DataFrame:
    """One row per labelled spectrum: ``rawbase``, ``scan``, I/L-merged ``pep_gt``, and ``nAA``."""
    gt = pd.read_parquet(GT_PARQUET)
    gt["pep_gt"] = gt["peptide_unmod"].map(ev.il)
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "pep_gt"]].copy()
    lab["nAA"] = lab["pep_gt"].str.len()
    return lab


def _metrics(pred_dir: str, lab: pd.DataFrame, lengths: list[int]) -> pd.DataFrame:
    """Per-length recall and precision for one model.

    Parameters
    ----------
    pred_dir : str
        Directory of ``*_predictions.csv`` for the model.
    lab : pd.DataFrame
        Labelled spectra from :func:`_labels`.
    lengths : list[int]
        Exact peptide lengths to report.

    Returns
    -------
    pd.DataFrame
        One row per length with ``n_labeled``, ``n_predicted``, ``recall`` and ``precision``.
    """
    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    preds["pep_pred"] = preds[pep_col].map(ev.il)
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds = preds.drop_duplicates(["rawbase", "scan"])

    scoped = lab[lab["rawbase"].isin(set(preds["rawbase"]))]
    m = scoped.merge(preds[["rawbase", "scan", "pep_pred"]], on=["rawbase", "scan"], how="left")
    m["pep_pred"] = m["pep_pred"].fillna("")
    m["exact"] = m["pep_pred"] == m["pep_gt"]

    rows = []
    for length in lengths:
        d = m[m["nAA"] == length]
        made = d[d["pep_pred"] != ""]
        rows.append(
            {
                "nAA": length,
                "n_labeled": len(d),
                "n_predicted": len(made),
                "recall": d["exact"].mean() if len(d) else float("nan"),
                "precision": made["exact"].mean() if len(made) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _draw(ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str) -> None:
    """Plot one metric against exact peptide length, one line per model."""
    for model_key, d in frames.items():
        ax.plot(
            d["nAA"].astype(str),
            d[metric_col],
            marker=model_marker(model_key),
            color=model_color(model_key),
            label=MODEL_DISPLAY[model_key],
        )
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)


@app.command()
def main(
    lengths: str = typer.Option("8,9,10,11", "--lengths", help="Comma-separated exact peptide lengths."),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla1_length_recall", "--name", help="Output basename."),
) -> None:
    """Render the three-panel HLA-I peptide recall + precision + search-recovery figure."""
    apply_panel_style()
    want = [int(x) for x in lengths.split(",") if x.strip()]
    lab = _labels()

    frames = {}
    for key, pred_dir in MODEL_PRED_DIRS.items():
        d = _metrics(pred_dir, lab, want)
        frames[key] = d
        logger.info(f"{key}: n_labeled={int(d['n_labeled'].sum()):,} recall={d['recall'].mean():.4f}")

    denoms = {int(d["n_labeled"].sum()) for d in frames.values()}
    if len(denoms) > 1:
        logger.warning(f"models do not share a denominator: {sorted(denoms)}")

    fig, (ax_rec, ax_prec, ax_se) = plt.subplots(1, 3, figsize=(DBL_W, DBL_W * 0.34))
    _draw(ax_rec, frames, "recall", "Peptide exact recall")
    _draw(ax_prec, frames, "precision", "Peptide precision")
    draw_recovery(ax_se, load_recovery(BENCH, list(MODEL_PRED_DIRS)))
    ax_rec.set_ylabel("exact / labelled spectra")
    ax_prec.set_ylabel("exact / predicted spectra")
    for ax, letter in ((ax_rec, "a"), (ax_prec, "b"), (ax_se, "c")):
        panel_letter(ax, letter)
    ax_rec.legend(frameon=False, loc="lower left", ncol=2, fontsize=6)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved {name}.{{pdf,png}} to {out_dir}")


if __name__ == "__main__":
    app()
