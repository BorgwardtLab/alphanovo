"""Build the memory-mappable pool artifact for one (or all) individuals.

This is the distributable, build-once step: each individual's productive AIRR is
read and turned into a compact pool artifact (see :mod:`pipeline_core`) that the
downstream matching / rarefaction / null / region steps share by mmap instead of
rebuilding. Run one sample per SLURM array task for parallelism.

Pipeline
--------
::

    igblast/sample_S*/airr.tsv  ->  <PLASMA_BCR_POOL_DIR>/pool_S*.{seq.npy,off.npy,meta.parquet}
"""

from __future__ import annotations

from pathlib import Path

import pipeline_core as pc
import typer
from loguru import logger
from plasma_bcr_data import N_INDIVIDUALS

app = typer.Typer(add_completion=False)


@app.command()
def main(
    sample: int = typer.Option(0, "--sample", help="Sample 1-18 to build (0 = all, sequential)"),
    pool_dir: Path = typer.Option(pc.POOL_DIR, "--pool-dir", help="Output directory for pool artifacts"),
) -> None:
    """Build pool artifact(s)."""
    samples = [sample] if sample else range(1, N_INDIVIDUALS + 1)
    for ind in samples:
        n = pc.write_pool(ind, pool_dir)
        logger.info(f"S{ind:02d}: {n:,} pool records -> {pool_dir}")


if __name__ == "__main__":
    app()
