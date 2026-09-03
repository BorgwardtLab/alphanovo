"""PXD006939 HLA-I per-sample "well" figure: one sample's A/B/C alleles, reference logo + de novo binder counts.

The per-sample analogue of the A375 logo_binder_counts figure: each cell is one of the sample's own alleles,
with the reference motif logo and per-model binder counts from that sample's de novo peptides, stacked one
locus per row (shared layout in ``shared/logo_binder_panel.py``, best binder rate bold). Reads
``binder_counts_by_sample_pxd6939.tsv`` from ``materialize_hla1_binder_counts_persample.py``.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_wells --sample 'CD165'
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer

from experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_logo_binder_counts import _hla, binder_count_models
from experiments.immunopeptidomics.hla_1.reference_binder_counts_data import reference_information_matrix
from experiments.immunopeptidomics.shared.logo_binder_panel import render_locus_panel
from experiments.immunopeptidomics.shared.panel_style import apply_panel_style

FIGDIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla")
COUNTS = FIGDIR / "binder_counts_by_sample_pxd6939.tsv"
REF_DIR = FIGDIR / "logo_binder_pipeline" / "data" / "reference_generated"
OUTDIR = FIGDIR / "figures" / "hla_1" / "pxd6939_hla1"

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def run(sample: str = typer.Option("CD165", help="Sample ('well') to render.")) -> None:
    """Render one sample's alleles as reference-logo + binder-count cells, stacked one locus per row."""
    apply_panel_style()
    plt.rcParams["svg.fonttype"] = "path"
    models = binder_count_models()
    counts = pd.read_csv(COUNTS, sep="\t")
    sub = counts[counts["sample"] == sample]
    if sub.empty:
        raise ValueError(f"sample {sample} not in {COUNTS}")
    alleles = list(dict.fromkeys(sub.sort_values("allele")["allele"]))

    fig = render_locus_panel(
        alleles,
        sub,
        lambda a: reference_information_matrix(_hla(a), REF_DIR),
        lambda a: a,
        models,
        {k: k for k in models},
        suptitle=f"PXD006939 HLA-I — sample {sample}",
    )
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUTDIR / f"pxd6939_hla1_well_{sample}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {OUTDIR}/pxd6939_hla1_well_{sample}.png")


if __name__ == "__main__":
    app()
