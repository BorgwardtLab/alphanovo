"""Render the DTU reference PSSMs as PDF sequence logos.

Loads each ``.mat`` file via the project's ``load_reference_pssm`` (which applies
the NetMHC log-odds → probability conversion and I→L merge), converts the
probability matrix to an information-content matrix via ``logomaker``, and
plots with the same style as ``plot_logos.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import logomaker
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from _motif_utils import AMINO_ACIDS, find_reference_mat, load_reference_pssm
from loguru import logger
from run_comparison import REFERENCE_DIR

app = typer.Typer()
RCPARAMS_PATH = Path(__file__).parent.parent.parent / "alphanovo" / "utils" / "figures" / "rcparams.json"

A375_ALLELES = (
    "HLA-A01:01",
    "HLA-A02:01",
    "HLA-B44:03",
    "HLA-B57:01",
    "HLA-C06:02",
    "HLA-C16:02",
)


def apply_style() -> None:
    if RCPARAMS_PATH.exists():
        with RCPARAMS_PATH.open() as f:
            mpl.rcParams.update(json.load(f))


def render(allele: str, output_dir: Path) -> Path:
    """Render one reference logo and save it.

    Returns
    -------
    Path
        Path to the saved PDF.
    """
    mat_path = find_reference_mat(allele, REFERENCE_DIR)
    if mat_path is None:
        raise FileNotFoundError(f"No DTU .mat for {allele}")
    prob = load_reference_pssm(mat_path)
    prob_df = pd.DataFrame(prob, columns=list(AMINO_ACIDS))
    info_df = logomaker.transform_matrix(prob_df, from_type="probability", to_type="information")

    fig, ax = plt.subplots(figsize=(10, 2.5))
    logomaker.Logo(
        info_df,
        ax=ax,
        color_scheme="chemistry",
        stack_order="big_on_top",
        show_spines=False,
        vsep=0.005,
    )
    ax.set_ylabel("Information (bits)")
    ax.set_xlabel("Position")
    ax.set_title(f"{allele} — DTU reference")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.tight_layout()

    safe = allele.replace("*", "").replace(":", "_")
    out_path = output_dir / f"{safe}_logo.pdf"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out_path}")
    return out_path


@app.command()
def main(
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Where to save PDFs"),
) -> None:
    apply_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    for allele in A375_ALLELES:
        render(allele, output_dir)
    logger.info(f"Wrote {len(A375_ALLELES)} reference logos to {output_dir}")


if __name__ == "__main__":
    app()
