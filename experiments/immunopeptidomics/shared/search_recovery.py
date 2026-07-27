"""De-novo-vs-search recovery panel, shared by the HLA-I and HLA-II length figures.

MSFragger built the PXD006939 ground truth, so the search engine cannot be scored against its own output.
What *is* measurable is the de novo side: ``denovo_search_recovery``, the fraction of search-engine peptides
a de novo model also reports. Read from the committed ``eval_{model}_overall.csv`` tables rather than
recomputed, so the panel always agrees with the headline eval.

Deliberately excludes ``novel_peptides`` (peptides de novo reports that the search did not). That count
spans ~20x across models on the same data and tracks how much a model emits rather than how well it
sequences, so plotting it unfiltered rewards promiscuity. Validate novel peptides against a binding
predictor before making any claim from them.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY, model_color


def load_recovery(bench_dir: str, model_keys: list[str]) -> pd.Series:
    """De-novo-vs-search recovery per model, ascending.

    Parameters
    ----------
    bench_dir : str
        Directory holding the ``eval_{model}_overall.csv`` tables.
    model_keys : list[str]
        Model keys to read; models without a table are skipped.

    Returns
    -------
    pd.Series
        ``denovo_search_recovery`` indexed by model key, sorted ascending so the best model plots at the
        top of a horizontal bar panel.
    """
    vals = {}
    for key in model_keys:
        path = f"{bench_dir}/eval_{key}_overall.csv"
        if os.path.exists(path):
            vals[key] = float(pd.read_csv(path)["denovo_search_recovery"].iloc[0])
    if not vals:
        raise FileNotFoundError(f"no eval_*_overall.csv under {bench_dir}")
    return pd.Series(vals).sort_values()


def draw_recovery(ax: plt.Axes, recovery: pd.Series, title: str = "De novo vs search") -> None:
    """Horizontal per-model bars of search-peptide recovery, value-labelled."""
    ys = list(range(len(recovery)))
    ax.barh(ys, recovery.to_numpy(), color=[model_color(k) for k in recovery.index], height=0.68, zorder=3)
    for y, v in zip(ys, recovery.to_numpy(), strict=True):
        ax.text(v + 0.02, y, f"{v:.3f}", va="center", fontsize=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([MODEL_DISPLAY[k] for k in recovery.index])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("search peptides recovered")
    ax.set_title(title)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6, zorder=0)
