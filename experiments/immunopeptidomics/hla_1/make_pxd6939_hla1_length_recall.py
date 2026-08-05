"""PXD006939 HLA-I de novo peptide recall and precision as a function of peptide length.

The class-I analogue of ``hla_2/make_pxd6939_length_recall.py``. Class-I ligands occupy a narrow 8-11mer
window, so the class-II length bins (``<=12``/``13-15``/…) collapse every peptide into a single bucket and
the committed ``eval_{model}_per_length.csv`` tables are degenerate (one ``<=12`` row). This script
therefore recomputes the metrics per *exact* peptide length straight from the ground truth and each
model's predictions, rather than reading those tables.

Recall is ``exact / n_labeled`` (a spectrum the model skipped counts as a miss). Precision is
``exact / n_predicted``. Both are keyed on the ground-truth peptide length, so the panels share an x-axis
and a denominator population; they separate only for models that decline to predict on some spectra. Pale
bars behind both panels are the labelled-spectrum population of each length, so a swing on a thin bin
cannot be mistaken for a swing that matters.

The third panel turns the comparison around: the fraction of search-engine peptides each de novo model also
reports, read from the committed overall eval tables. The fourth asks whether de novo reproduces the allele's
binding motif on the same PSMs the search recovered -- see ``make_pxd6939_hla1_motif_mirror.py``.

Matching follows ``shared/eval_model.py``: I/L-merged, modifications stripped, top beam only, and the
labelled set restricted to raw files the model actually produced predictions for.

``--deleaked`` recomputes every panel on the train/test-deleaked ground truth, which keeps only GT peptides
absent from every training-sequence list: the only subset on which "de novo" means inferred rather than
recalled. The ground truth, the eval tables behind panel c and the output basename move together.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall --deleaked
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror import top_allele_mirror
from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import MODEL_PRED_DIRS
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import variant
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo
from experiments.immunopeptidomics.shared.motifs import cores_to_heights
from experiments.immunopeptidomics.shared.panel_style import (
    DBL_W,
    MODEL_DISPLAY,
    PANELS_DIR,
    apply_panel_style,
    count_backdrop,
    draw_order,
    model_color,
    model_handles,
    model_marker,
    panel_letter,
)
from experiments.immunopeptidomics.shared.search_recovery import draw_recovery, load_recovery

app = typer.Typer(add_completion=False, help=__doc__)


def draw_length_metric(
    ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series
) -> None:
    """Plot one metric against exact peptide length, one line per model, over the bin-population backdrop.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    frames : dict[str, pd.DataFrame]
        Model key -> :func:`denovo_spectra.per_length` table.
    metric_col : str
        Column to plot, ``"recall"`` or ``"precision"``.
    title : str
        Panel title.
    counts : pd.Series
        Labelled-spectrum population per length, indexed by length in plot order. Doubles as the x order.
    """
    count_backdrop(ax, counts.to_numpy())
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("nAA")[metric_col].reindex(counts.index),
            marker=model_marker(model_key),
            color=model_color(model_key),
        )
    ax.set_xticks(list(xs), [str(v) for v in counts.index])
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)


@app.command()
def main(
    lengths: str = typer.Option("8,9,10,11", "--lengths", help="Comma-separated exact peptide lengths."),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla1_length_recall", "--name", help="Output basename."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-I recall + precision + search-recovery + motif-mirror figure."""
    apply_panel_style()
    want = [int(x) for x in lengths.split(",") if x.strip()]
    gt, eval_dir, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    lab = ds.load_labels(gt)

    preds, frames = {}, {}
    for key, pred_dir in MODEL_PRED_DIRS.items():
        preds[key] = ds.load_top_beam(pred_dir)
        frames[key] = ds.per_length(ds.scored_spectra(preds[key], lab), want)
        logger.info(
            f"{key}: n_labeled={int(frames[key]['n_labeled'].sum()):,} recall={frames[key]['recall'].mean():.4f}"
        )

    denoms = {int(d["n_labeled"].sum()) for d in frames.values()}
    if len(denoms) > 1:
        logger.warning(f"models do not share a denominator: {sorted(denoms)}")

    counts = lab["nAA"].value_counts().reindex(want, fill_value=0)
    recovery = load_recovery(eval_dir, list(MODEL_PRED_DIRS))

    allele, up, down = top_allele_mirror(gt)
    fig, (ax_rec, ax_prec, ax_se, ax_mirror) = plt.subplots(
        1, 4, figsize=(DBL_W, DBL_W * 0.30), width_ratios=[1.1, 1.1, 1.0, 1.0]
    )
    draw_length_metric(ax_rec, frames, "recall", "Peptide exact recall", counts)
    draw_length_metric(ax_prec, frames, "precision", "Peptide precision", counts)
    draw_recovery(ax_se, recovery)
    # Bits ceiling from the data: the 4.4-bit default leaves an anchor-dominated class-I motif at half
    # height in a panel this narrow.
    peak = max(float(cores_to_heights(side)[0].sum(axis=1).max()) for side in (up, down) if side)
    stats = draw_mirror_logo(ax_mirror, up, down, ylim=np.ceil(peak * 2) / 2, tick_fs=6.5)
    # Latin Modern Roman has no U+03C1, so rho renders through mathtext.
    ax_mirror.set_title(f"{allele}   $\\rho$={stats['similarity']:.2f}")
    ax_mirror.set_xlabel("peptide position")
    ax_mirror.set_ylabel(f"bits — search $\\uparrow$ / {MODEL_DISPLAY['alphanovo']} $\\downarrow$", fontsize=6.0)
    ax_mirror.text(
        0.97,
        0.97,
        f"n={int(stats['n_up']):,} / {int(stats['n_down']):,}",
        transform=ax_mirror.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        color="#666666",
    )
    ax_rec.set_ylabel("exact / labelled spectra")
    ax_prec.set_ylabel("exact / predicted spectra")
    for ax, letter in ((ax_rec, "a"), (ax_prec, "b"), (ax_se, "c"), (ax_mirror, "d")):
        panel_letter(ax, letter)

    # Legend order stays canonical (AlphaNovo first) even though AlphaNovo is drawn last.
    handles = model_handles(frames)
    labels = [h.get_label() for h in handles]
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=6.5, frameon=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    basename = f"{name}{suffix}"
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{basename}.{ext}")
    plt.close(fig)
    print(f"saved {basename}.{{pdf,png}} to {out_dir}")


if __name__ == "__main__":
    app()
