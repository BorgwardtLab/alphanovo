"""Assemble a self-contained, offline-recompilable HLA figure bundle.

The bundle holds the rendered panels plus everything needed to re-render them at any
size on a laptop with matplotlib alone: the cached stage-2 tables (``data/``), the DTU
reference PSSMs (``data/reference/``), and the render code (``code/``). The heavy
upstream inputs (the IFN-gamma ``.h5ad`` and DIA-NN reports) are never copied; the
renderer reads the cached intermediates via ``--cached-dir`` instead.

The vector panels themselves are produced by a subsequent cached-mode render pass over
the bundle's own ``data/`` (see the accompanying sbatch), which also proves the bundle
is self-contained.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from loguru import logger

OUT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla")
BUNDLE = OUT / "figure_bundle"
DATA_SRC = OUT / "data"
PIPELINE_DATA = OUT / "logo_binder_pipeline" / "data"
REFERENCE_SRC = PIPELINE_DATA / "reference"
BINDER_CURVE_SRC = PIPELINE_DATA / "binder_recovery" / "binder_curve.tsv"
COUNTS_SRC = OUT / "reference_binder_counts_unfiltered.tsv"

REPO = Path("/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/logo_plot_pipeline")
EXP = REPO / "experiments" / "hla"

JACCARD_PREFIX = "ifngamma_alphanovo_only_all_diann_technical_vs_case_control_pool_b"

DATA_FILES = [
    (COUNTS_SRC, "reference_binder_counts_unfiltered.tsv"),
    (DATA_SRC / "ifngamma_hydrophobic.tsv", "ifngamma_hydrophobic.tsv"),
    (DATA_SRC / f"{JACCARD_PREFIX}_pairwise.tsv", f"{JACCARD_PREFIX}_pairwise.tsv"),
    (DATA_SRC / f"{JACCARD_PREFIX}_summary.tsv", f"{JACCARD_PREFIX}_summary.tsv"),
    (DATA_SRC / f"{JACCARD_PREFIX}_paired_summary.tsv", f"{JACCARD_PREFIX}_paired_summary.tsv"),
    (BINDER_CURVE_SRC, "binder_curve.tsv"),
]

CODE_FILES = [
    "plot_reference_binder_counts.py",
    "motifs.py",
    "reference_binder_counts_data.py",
    "ifngamma_config.yaml",
]
VENDORED_CONFIG = REPO / "alphanovo" / "utils" / "figures" / "config.py"

REQUIREMENTS = "pandas\nnumpy\nmatplotlib\nscipy\npyyaml\nloguru\ntyper\n"

README = """# HLA immunopeptidome figure bundle

Standalone, offline-recompilable panels for the A375 HLA-I de novo benchmark. Everything
recompiles from the cached tables in `data/` with matplotlib alone — no NetMHCpan, no
`scanpy`/`anndata`, no cluster data.

Contents:

- `figures/`         the 14 panels as PDF + SVG (vector; resize losslessly)
- `data/`            the cached tables the render reads (TSV)
- `data/reference/`  the 6 DTU reference PSSMs (`.mat`) for the sequence logos
- `code/`            render scripts + a vendored `alphanovo.utils.figures.config`
- `requirements.txt` Python deps to re-render locally

## Setup (once)

    cd code
    python -m venv .venv && . .venv/bin/activate     # or: uv venv && . .venv/bin/activate
    pip install -r ../requirements.txt

## Panels

| file                                   | `--panels` key |
|----------------------------------------|----------------|
| panel_logo_HLA-A01_01 … HLA-C16_02 (6) | logos          |
| panel_binder_curves_10ms / _3ms        | curves         |
| panel_model_legend                     | legend         |
| panel_ifngamma_{alphanovo,no_alphanovo}_{n,c} (4) | ifngamma  |
| panel_jaccard                          | jaccard        |

## Recompile ALL panels

From `code/`:

    python plot_reference_binder_counts.py \\
        --cached-dir ../data --reference-dir ../data/reference \\
        --output-dir ../figures --formats pdf,svg

## Recompile ONE panel family

Pass its key to `--panels` (comma list allowed, e.g. `logos,jaccard`):

    python plot_reference_binder_counts.py \\
        --cached-dir ../data --reference-dir ../data/reference \\
        --output-dir ../figures --panels logos --formats pdf,svg

- `--cached-dir ../data` makes the renderer read the cached stage-2 tables instead of the
  upstream h5ad/DIA-NN reports. Without it the script would try to rebuild from cluster data.
- `--formats` accepts any of `png,pdf,svg`.
- A panel subset only touches the files it needs (logos -> counts + `reference/`; curves ->
  `binder_curve.tsv`; ifngamma -> `ifngamma_hydrophobic.tsv`; jaccard -> the three jaccard TSVs)
  and leaves the other rendered panels in `figures/` untouched.

## Resize a panel

Each panel's `figsize=(width, height)` (inches) lives in `render_individual_panels` in
`code/plot_reference_binder_counts.py`:

- logos          -> `plt.figure(figsize=(2.15, 1.85))`
- binder curves  -> `plt.subplots(2, 1, figsize=(2.45, 2.30))`
- legend         -> `plt.subplots(figsize=(1.25, 1.35))`
- ifngamma       -> `plt.subplots(figsize=(2.15, 1.75))`
- jaccard        -> `plt.subplots(figsize=(2.20, 1.85))`

Edit the one you want, then re-run the recompile command above for just that panel family.
"""


def main() -> None:
    """Build the self-contained HLA figure bundle (data + reference + code + README)."""
    data_dir = BUNDLE / "data"
    (data_dir / "reference").mkdir(parents=True, exist_ok=True)
    for src, name in DATA_FILES:
        shutil.copy2(src, data_dir / name)
    logger.info(f"copied {len(DATA_FILES)} cached tables to {data_dir}")

    mats = sorted(REFERENCE_SRC.glob("*.mat"))
    for mat in mats:
        shutil.copy2(mat, data_dir / "reference" / mat.name)
    logger.info(f"copied {len(mats)} DTU reference PSSMs")

    code_dir = BUNDLE / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for f in CODE_FILES:
        shutil.copy2(EXP / f, code_dir / f)

    vendored = code_dir / "alphanovo" / "utils" / "figures"
    vendored.mkdir(parents=True, exist_ok=True)
    for pkg in (code_dir / "alphanovo", code_dir / "alphanovo" / "utils", vendored):
        (pkg / "__init__.py").write_text("")
    shutil.copy2(VENDORED_CONFIG, vendored / "config.py")
    logger.info("copied render code and vendored alphanovo.utils.figures.config")

    (BUNDLE / "requirements.txt").write_text(REQUIREMENTS)
    (BUNDLE / "README.md").write_text(README)
    logger.info(f"bundle assembled at {BUNDLE}")


if __name__ == "__main__":
    main()
