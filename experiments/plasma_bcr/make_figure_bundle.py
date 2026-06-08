"""Assemble self-contained paper-figure bundles, one per AlphaNovo variant.

Each bundle holds the rendered panels plus everything needed to re-render them at any
size locally: the input tables (``data/``), a small extracted repertoire subset for the
panel-B V(D)J tracks (``pool_records/``), and the render code (``code/``). The vector
panels themselves are produced by a subsequent ``14``/``15`` render pass (see the
accompanying sbatch).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from loguru import logger

OUT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr")
BUNDLE = OUT / "figure_bundle"
POOL_DIR = OUT / "pools_fulldepth"
REPO = Path("/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel")
EXP = REPO / "experiments" / "plasma_bcr"
N = 18
VARIANTS = ["peptdeep_1pp", "peptdeep_2pp", "peptdeep_retrained_1pp", "peptdeep_retrained_2pp"]

POOL_RECORD_COLS = [
    "sequence_id",
    "locus",
    "v_call",
    "j_call",
    "cdr3_aa",
    "sequence_alignment_aa",
    "fwr1_aa",
    "cdr1_aa",
    "fwr2_aa",
    "cdr2_aa",
    "fwr3_aa",
    "fwr4_aa",
]
DATA_FILES = [
    "peptides_classified.parquet",
    "validated_candidates.tsv",
    "cdr_overlap.tsv",
    "cdr_overlap_summary.tsv",
    "05_bcr_matches/peptide_match_summary.tsv",
    "05_bcr_matches/peptide_matches.tsv",
    "12_depth_rarefaction/rarefaction_by_depth.tsv",
    "13_matching_null/null_summary.tsv",
    "13_matching_null/null_draws.tsv",
]
CODE_FILES = ["14_main_figure.py", "15_supplement.py", "panels.py", "plasma_bcr_data.py", "bcr.py", "pipeline_core.py"]

README = """# Plasma BCR proteome-panel figure bundle

One directory per AlphaNovo model variant
(`peptdeep_1pp`, `peptdeep_2pp`, `peptdeep_retrained_1pp`, `peptdeep_retrained_2pp`). Each holds:

- `figures/`      the 8 panels as PDF + SVG (vector; resize losslessly)
- `data/`         the tables the render reads (parquet + tsv)
- `pool_records/` minimal repertoire records the panel-B V(D)J tracks need

Shared:

- `code/`            render scripts (`14_main_figure.py`, `15_supplement.py`, `panels.py`, helpers)
- `requirements.txt` Python deps to re-render locally

## Setup (once)

    cd code
    python -m venv .venv && . .venv/bin/activate     # or: uv venv && . .venv/bin/activate
    pip install -r ../requirements.txt

## Panels

| file                              | script | `--panels` key |
|-----------------------------------|--------|----------------|
| panel_A_funnel                    | 14     | A           |
| panel_B_track_gallery             | 14     | B           |
| panel_C_region                    | 14     | C           |
| panel_D_individual_common_circle  | 14     | D           |
| panel_E_retained_by_donor         | 14     | E           |
| supp_null                         | 15     | null        |
| supp_rarefaction                  | 15     | rarefaction |
| supp_upset_bcr_supported          | 15     | upset       |

## Recompile ONE figure

From `code/`, set `V` to the variant dir and pass the panel key to `--panels`:

    V=../peptdeep_1pp
    PLASMA_BCR_POOL_DIR=$V/pool_records python 14_main_figure.py \\
        --results-dir $V/data --figures-dir $V/figures --panels C --formats pdf,svg

    PLASMA_BCR_POOL_DIR=$V/pool_records python 15_supplement.py \\
        --results-dir $V/data --figures-dir $V/figures \\
        --rarefaction-results-dir $V/data --panels rarefaction --formats pdf,svg

- `--panels` takes a comma list (`A,C,E` or `null,upset`); omit it or use `--panels all` for everything.
- `--formats` accepts any of `png,pdf,svg`.
- Only panel **B** needs `pool_records`; every other panel reads only `data/`, so you can drop
  the `PLASMA_BCR_POOL_DIR=...` prefix when recompiling A/C/D/E or the supplements.

## Resize a panel

Each panel has its own `figsize=(width, height)` in inches:

- panels A-E   -> `code/14_main_figure.py` (the `save_panel(..., figsize=(w, h))` call)
- supplements  -> `code/15_supplement.py` (the `figsize=(w, h)` in each block)

Edit the one you want, then re-run the recompile command above for just that panel.
"""


def main() -> None:
    """Build the per-variant figure bundles (data + pool_records + code + README)."""
    needed: dict[str, dict[int, set[str]]] = {}
    for tag in VARIANTS:
        rd = OUT / f"results_fulldepth_{tag}"
        for rel in DATA_FILES:
            dst = BUNDLE / tag / "data" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rd / rel, dst)
        pm = pd.read_csv(rd / "05_bcr_matches" / "peptide_matches.tsv", sep="\t", usecols=["individual", "sequence_id"])
        needed[tag] = {int(ind): set(g["sequence_id"]) for ind, g in pm.groupby("individual")}
        (BUNDLE / tag / "pool_records").mkdir(parents=True, exist_ok=True)
        logger.info(f"{tag}: copied data; {sum(len(v) for v in needed[tag].values()):,} track records to extract")

    for ind in range(1, N + 1):
        meta = pd.read_parquet(POOL_DIR / f"pool_S{ind:02d}.meta.parquet", columns=POOL_RECORD_COLS)
        for tag in VARIANTS:
            ids = needed[tag].get(ind, set())
            subset = meta[meta["sequence_id"].isin(ids)]
            subset.to_parquet(BUNDLE / tag / "pool_records" / f"pool_S{ind:02d}.meta.parquet", index=False)
        logger.info(f"extracted pool_records for Ind{ind:02d}")
        del meta

    code_dir = BUNDLE / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for f in CODE_FILES:
        shutil.copy2(EXP / f, code_dir / f)
    (BUNDLE / "requirements.txt").write_text("pandas\nnumpy\nmatplotlib\npyarrow\nloguru\ntyper\n")
    (BUNDLE / "README.md").write_text(README)
    logger.info(f"bundle assembled at {BUNDLE}")


if __name__ == "__main__":
    main()
