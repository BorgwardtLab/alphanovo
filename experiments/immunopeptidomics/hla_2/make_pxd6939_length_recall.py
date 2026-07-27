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

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer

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
BENCH = f"{IMMUNO}/external_bench/pxd6939"
LEN_ORDER = ["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]

MODEL_KEYS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo", "rnova"]

app = typer.Typer(add_completion=False, help=__doc__)


def _load(model_key: str) -> pd.DataFrame | None:
    """Per-length eval table for one model, with peptide precision derived from recall and coverage.

    Parameters
    ----------
    model_key : str
        Model key, e.g. ``"alphanovo"``.

    Returns
    -------
    pd.DataFrame | None
        Table ordered by length bin with an added ``peptide_precision`` column, or ``None`` when the
        model has no eval table on disk.
    """
    path = f"{BENCH}/eval_{model_key}_per_length.csv"
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d["peptide_precision"] = d["peptide_exact_recall"] / d["coverage"]
    d["len_bin"] = pd.Categorical(d["len_bin"], categories=LEN_ORDER, ordered=True)
    return d.sort_values("len_bin")


def _draw(ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str) -> None:
    """Plot one metric against length bin, one line per model."""
    for model_key, d in frames.items():
        ax.plot(
            d["len_bin"].astype(str),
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
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_length_recall", "--name", help="Output basename."),
) -> None:
    """Render the three-panel peptide recall + precision + search-recovery figure."""
    apply_panel_style()
    frames = {k: d for k in MODEL_KEYS if (d := _load(k)) is not None}
    if not frames:
        raise FileNotFoundError(f"no eval_*_per_length.csv under {BENCH}")

    fig, (ax_rec, ax_prec, ax_se) = plt.subplots(1, 3, figsize=(DBL_W, DBL_W * 0.34))
    _draw(ax_rec, frames, "peptide_exact_recall", "Peptide exact recall")
    _draw(ax_prec, frames, "peptide_precision", "Peptide precision")
    draw_recovery(ax_se, load_recovery(BENCH, MODEL_KEYS))
    ax_rec.set_ylabel("exact / labelled spectra")
    ax_prec.set_ylabel("exact / predicted spectra")
    for ax, letter in ((ax_rec, "a"), (ax_prec, "b"), (ax_se, "c")):
        panel_letter(ax, letter)
    ax_rec.legend(frameon=False, loc="upper right", ncol=2, fontsize=6)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved {name}.{{pdf,png}} to {out_dir}")


if __name__ == "__main__":
    app()
