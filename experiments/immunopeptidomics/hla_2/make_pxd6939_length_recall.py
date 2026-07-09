"""PXD006939 HLA-II de novo recall as a function of peptide length.

Class-II ligands are a ragged 9-25mer ladder and de novo models characteristically degrade on the long
peptides; a single overall recall hides that. Reads the per-length eval tables written by
``eval_model.py`` (``eval_{model}_per_length.csv``) and tiles peptide-exact and AA recall vs length bin
as separate single-column panels.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    apply_panel_style,
    model_color,
    model_marker,
    save_tile,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/external_bench/pxd6939"
LEN_ORDER = ["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]

MODEL_KEYS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo", "rnova"]


def _load(model_key: str) -> pd.DataFrame | None:
    path = f"{BENCH}/eval_{model_key}_per_length.csv"
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d["len_bin"] = pd.Categorical(d["len_bin"], categories=LEN_ORDER, ordered=True)
    return d.sort_values("len_bin")


def _tile(metric_col: str, title: str, out_name: str) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.85))

    for model_key in MODEL_KEYS:
        d = _load(model_key)
        if d is None:
            continue
        ax.plot(
            d["len_bin"].astype(str),
            d[metric_col],
            marker=model_marker(model_key),
            color=model_color(model_key),
            label=MODEL_DISPLAY[model_key],
        )

    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    save_tile(fig, out_name)


def main() -> None:
    apply_panel_style()
    _tile("peptide_exact_recall", "Peptide exact recall", "pxd6939_length_recall_peptide")
    _tile("aa_recall", "Amino-acid recall", "pxd6939_length_recall_aa")


if __name__ == "__main__":
    main()
