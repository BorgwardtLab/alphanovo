"""PXD006939 HLA-I per-allele reference-logo + per-model de novo binder-count grid.

The class-I analogue of the A375 ``logo_binder_counts`` figure: alleles are stacked one locus per row
(A row, B row, C row), each cell a reference sequence-logo over a per-model binder-count table (best binder
RATE bold, runner-up italic). Shared layout lives in ``shared/logo_binder_panel.py``. Reads the combined
counts TSV from ``materialize_hla1_binder_counts.py``.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_logo_binder_counts
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer

from experiments.immunopeptidomics.hla_1.reference_binder_counts_data import reference_information_matrix
from experiments.immunopeptidomics.shared.logo_binder_panel import render_locus_panel
from experiments.immunopeptidomics.shared.panel_style import apply_panel_style

FIGDIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla")
COUNTS = FIGDIR / "reference_binder_counts_pxd6939.tsv"
REF_DIR = FIGDIR / "logo_binder_pipeline" / "data" / "reference_generated"
OUTDIR = FIGDIR / "figures" / "hla_1" / "pxd6939_hla1"
MODELS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo"]
# Well-powered, AlphaNovo-leading 2-per-locus default panel (stacks cleanly A/B/C). Pass --alleles for all 35.
DEFAULT_ALLELES = "A*01:01,A*02:01,B*15:01,B*38:01,C*04:01,C*07:02"

app = typer.Typer(add_completion=False, help=__doc__)


def _hla(allele: str) -> str:
    """``A*02:01`` -> ``HLA-A02:01`` (reference_information_matrix / find_reference_mat form)."""
    return "HLA-" + allele.replace("*", "")


@app.command()
def run(
    alleles: str = typer.Option(DEFAULT_ALLELES, help="Comma-separated alleles to show, stacked one locus per row."),
    name: str = typer.Option("pxd6939_hla1_logo_binder_counts", help="Output basename."),
) -> None:
    """Render the reference-logo + binder-count grid (one locus per row) for the selected alleles."""
    apply_panel_style()
    plt.rcParams["svg.fonttype"] = "path"  # flatten text to vector paths for font-independent SVG embedding
    counts = pd.read_csv(COUNTS, sep="\t")
    have = set(counts["allele"])
    allele_list = [a.strip() for a in alleles.split(",") if a.strip() in have]
    if not allele_list:
        raise ValueError(f"none of the requested alleles are in {COUNTS}")

    fig = render_locus_panel(
        allele_list,
        counts,
        lambda a: reference_information_matrix(_hla(a), REF_DIR),
        lambda a: a,
        MODELS,
        {k: k for k in MODELS},
    )
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUTDIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {OUTDIR}/{name}.png")


if __name__ == "__main__":
    app()
