"""A375 HLA-I in-house (no-GT) comparison panels.

No search-engine ground truth exists for the in-house A375 DDA, so models are compared on three
no-GT signals from ``a375_summary.csv``, each rendered as its own standalone panel in the shared panel
style: (1) class-I-length yield -- the fraction of predictions that are 8-11mers, the canonical class-I
ligand length; (2) binder validation -- the fraction of each model's confident predictions that
NetMHCpan-4.2 calls binders (best %Rank_EL <= 2 over the six A375 alleles) versus a shuffled decoy;
(3) confident-set diversity -- distinct confident peptides, since a model that repeats a few easy binders
can inflate (2) while covering little of the immunopeptidome.

Every panel names the models on its x axis, so no model key is factored out into a legend file.
"""

import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    MODEL_ORDER,
    apply_panel_style,
    model_color,
)

EXT = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/a375_hlai"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_1/a375"

# Candidate list and panel order only. RNovA never produced A375 predictions (its prediction directory
# is empty), and which of the rest is drawn is discovered from the summary table by load_summary().
MODEL_KEYS = [k for k in MODEL_ORDER if k != "rnova"]

# The shuffled-decoy bar is a control series inside the binder panel, not a model, so it takes a neutral
# grey rather than anything out of the model palette.
DECOY_COLOR = "#bbbbbb"


def load_summary() -> tuple[pd.DataFrame, list[str]]:
    """The A375 no-GT summary table and the models it actually scores, in canonical panel order.

    Discovered from the file rather than assumed from MODEL_ORDER. A375 is an in-house DDA with no
    search ground truth, so it has no ``deleak.BENCHMARKS`` entry and ``models_with_eval`` -- which
    keys off a benchmark's eval dir -- does not apply; the only record of who was run through the A375
    pipeline is the row index of ``a375_summary.csv``, written by ``a375_eval.py``. The five
    PXD006939-only baselines have no A375 campaign, so they are absent from it and stay off these
    panels until they are run and scored, at which point they appear here with no code change.
    """
    path = Path(f"{EXT}/a375_summary.csv")
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run a375_eval.py first")
    summary = pd.read_csv(path).set_index("model")
    keys = [k for k in MODEL_KEYS if k in summary.index]
    if not keys:
        raise FileNotFoundError(f"{path} scores none of the candidate models {MODEL_KEYS}")
    logger.info(f"A375 no-GT panels: {len(keys)}/{len(MODEL_KEYS)} models measured -> {keys}")
    return summary, keys


def new_panel(keys: list[str], ylabel: str, title: str) -> tuple[plt.Figure, plt.Axes]:
    """Empty model-on-x panel with the model names, y label and title already set."""
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.85))
    ax.set_xticks(range(len(keys)), [MODEL_DISPLAY[k] for k in keys], rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return fig, ax


def save(fig: plt.Figure, name: str) -> None:
    """Write one panel as PNG and PDF under OUTDIR."""
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUTDIR}/{name}.{ext}")
    plt.close(fig)
    print(f"saved {OUTDIR}/{name}.png")


def main() -> None:
    """Render the three A375 no-ground-truth comparison panels."""
    apply_panel_style()
    os.makedirs(OUTDIR, exist_ok=True)
    s, keys = load_summary()
    x = range(len(keys))
    colors = [model_color(k) for k in keys]

    fig, ax = new_panel(
        keys,
        "fraction 8–11mers",  # noqa: RUF001
        "A375 class-I-length yield\n(fraction of predictions 8–11mers)",  # noqa: RUF001
    )
    yields = [s.loc[k, "frac_8_11"] for k in keys]
    ax.bar(x, yields, color=colors)
    for i, k in enumerate(keys):
        ax.text(i, yields[i] + 0.005, f"{int(s.loc[k, 'n_pred_8_11'] / 1000)}k", ha="center", va="bottom")
    save(fig, "panel_a375_hlai_length_yield")

    fig, ax = new_panel(
        keys,
        "binder fraction",
        "A375 binder validation (NetMHCpan-4.2)\nconfident predictions vs decoy, %Rank_EL ≤ 2",
    )
    w = 0.38
    ax.bar([i - w / 2 for i in x], [s.loc[k, "confident_binder_le2"] for k in keys], w, color=colors, label="confident")
    ax.bar(
        [i + w / 2 for i in x],
        [s.loc[k, "decoy_binder_le2"] for k in keys],
        w,
        color=DECOY_COLOR,
        label="shuffled decoy",
    )
    # Confident vs decoy is this panel's own contrast, not shared model identity, so the key stays here.
    ax.legend()
    save(fig, "panel_a375_hlai_binder_validation")

    fig, ax = new_panel(keys, "# unique peptides", "A375 confident-set diversity\n(distinct confident peptides)")
    ax.bar(x, [s.loc[k, "n_uniq_conf_peptides"] for k in keys], color=colors)
    save(fig, "panel_a375_hlai_diversity")

    cols = ["n_pred", "frac_8_11", "n_uniq_conf_peptides", "confident_binder_le2", "decoy_binder_le2"]
    print(s.loc[keys, cols].to_string())


if __name__ == "__main__":
    main()
