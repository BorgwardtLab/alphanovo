"""PXD006939 HLA-II de novo peptide recall and precision as a function of peptide length.

Class-II ligands are a ragged 9-25mer ladder and de novo models characteristically degrade on the long
peptides; a single overall number hides that. Reads the per-length eval tables written by ``eval_model.py``
(``eval_{model}_per_length.csv``) and tiles peptide-exact recall and peptide precision as a two-panel figure.

Recall is ``exact / n_labeled`` (a spectrum the model skipped counts as a miss). Precision is
``exact / n_predicted``, recovered from the same table as ``peptide_exact_recall / coverage`` since
``coverage = n_predicted / n_labeled``. Both are binned on the ground-truth peptide length, so the two
panels share an x-axis and a denominator population. Models that predict on every spectrum have
``coverage == 1`` and therefore identical recall and precision; the panels separate only for models that
decline to predict (CasaNovo's min-peaks filter, RNovA's FDR gate).
Pale bars behind both panels are the labelled-spectrum population of each bin, so a swing on a thin bin
cannot be mistaken for a swing that matters.

``--deleaked`` renders the same panels on the train/test-deleaked ground truth: the peptides absent from
every training-sequence list, i.e. the only subset on which "de novo" means inferred rather than recalled.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror import top_allele_mirror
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

LEN_ORDER = ["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]

MODEL_KEYS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo", "rnova"]

app = typer.Typer(add_completion=False, help=__doc__)


def _load(model_key: str, eval_dir: str) -> pd.DataFrame | None:
    """Per-length eval table for one model, with peptide precision derived from recall and coverage.

    Parameters
    ----------
    model_key : str
        Model key, e.g. ``"alphanovo"``.
    eval_dir : str
        Directory holding the ``eval_{model}_per_length.csv`` tables of the selected variant.

    Returns
    -------
    pd.DataFrame | None
        Table ordered by length bin with an added ``peptide_precision`` column, or ``None`` when the
        model has no eval table on disk.
    """
    path = f"{eval_dir}/eval_{model_key}_per_length.csv"
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d["peptide_precision"] = d["peptide_exact_recall"] / d["coverage"]
    d["len_bin"] = pd.Categorical(d["len_bin"], categories=LEN_ORDER, ordered=True)
    return d.sort_values("len_bin")


def _draw(ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series) -> None:
    """Plot one metric against length bin, one line per model, over the bin-population backdrop."""
    count_backdrop(ax, counts.to_numpy())
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("len_bin")[metric_col].reindex(counts.index),
            marker=model_marker(model_key),
            color=model_color(model_key),
        )
    # Six bin labels in a quarter-page panel collide head-on; rotation is cheaper than dropping labels.
    ax.set_xticks(list(xs), [str(v) for v in counts.index], rotation=45, ha="right")
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)


@app.command()
def main(
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla2_length_recall", "--name", help="Output basename."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-II recall + precision + search-recovery + motif-mirror figure."""
    apply_panel_style()
    gt_parquet, eval_dir, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    out_name = f"{name}{suffix}"
    frames = {k: d for k in MODEL_KEYS if (d := _load(k, eval_dir)) is not None}
    if not frames:
        raise FileNotFoundError(f"no eval_*_per_length.csv under {eval_dir}")
    allele, up, down = top_allele_mirror(gt_parquet)

    fig, (ax_rec, ax_prec, ax_se, ax_mirror) = plt.subplots(
        1, 4, figsize=(DBL_W, DBL_W * 0.30), width_ratios=[1.15, 1.15, 1.0, 1.05]
    )
    counts = pd.concat(frames.values()).groupby("len_bin", observed=True)["n_labeled"].max()
    _draw(ax_rec, frames, "peptide_exact_recall", "Peptide exact recall", counts)
    _draw(ax_prec, frames, "peptide_precision", "Peptide precision", counts)
    draw_recovery(ax_se, load_recovery(eval_dir, MODEL_KEYS))
    # Bits ceiling from the data, as in the class-I figure.
    peak = max(float(cores_to_heights(side)[0].sum(axis=1).max()) for side in (up, down) if side)
    stats = draw_mirror_logo(ax_mirror, up, down, open_groove=True, ylim=np.ceil(peak * 2) / 2, tick_fs=6.5)
    # Latin Modern Roman has no U+03C1, so rho renders through mathtext.
    ax_mirror.set_title(f"{allele}   $\\rho$={stats['similarity']:.2f}")
    ax_mirror.set_xlabel("relative core position")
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
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{out_name}.{ext}")
    plt.close(fig)
    print(f"saved {out_name}.{{pdf,png}} to {out_dir} (mirror: {allele})")


if __name__ == "__main__":
    app()
