"""Plot the MPNST predicted-vs-observed fragment-cosine distributions.

Separate from ``spectral_agreement.py`` because that script runs in a peptdeep-pinned
Python 3.11 environment where numpy is held below 2; adding matplotlib there perturbs the
resolution onto a numpy sdist that will not build against the cluster's GCC 7.5. This runs
in the repository environment and only needs the TSV.
Input is ``spectral_agreement.tsv`` from that script. Outputs are
``spectral_agreement.pdf``, ``spectral_agreement.png``, and the logged
per-group quartiles.

"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger

mpl.use("Agg")
import matplotlib.pyplot as plt

app = typer.Typer(add_completion=False)

GROUP_COLOURS = (("non-CDS", "#bf616a"), ("CDS control", "#5e81ac"))


@app.command()
def run(
    out_dir: Path = typer.Argument(..., help="Directory holding spectral_agreement.tsv."),
    min_matched: int = typer.Option(
        3,
        help="Drop peptides with fewer matched fragments; a cosine over one or two ions is noise.",
    ),
) -> None:
    """Draw overlaid cosine histograms and report the group medians."""
    scored = pd.read_csv(out_dir / "spectral_agreement.tsv", sep="\t")
    scored = scored[scored["matched_fragments"] >= min_matched]

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200)
    bins = np.linspace(0, 1, 41)
    for group, colour in GROUP_COLOURS:
        values = scored.loc[scored["group"] == group, "cosine"].dropna()
        if values.empty:
            continue
        ax.hist(
            values,
            bins=bins,
            alpha=0.55,
            color=colour,
            density=True,
            label=f"{group} (n={len(values):,}, median {values.median():.2f})",
        )
    ax.set_xlabel("cosine similarity, predicted vs observed MS2")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig((out_dir / "spectral_agreement").with_suffix(suffix), bbox_inches="tight")

    summary = scored.groupby("group")["cosine"].describe()[["count", "25%", "50%", "75%"]]
    logger.info(f"cosine by group (>= {min_matched} matched fragments):\n{summary.to_string()}")


if __name__ == "__main__":
    app()
