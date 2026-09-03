"""Export the spectra MSFragger never identified, so the external de novo models can be run on them.

The external models were run on ``mgf_labeled/`` -- the 645,191 GT-labelled spectra of the 31 searched raw
files. Those files hold 1,799,468 MS2 spectra in total, so 64% of the data no model except AlphaNovo has ever
seen, and "what does de novo add beyond the search engine" cannot be compared across models until they have.

This writes the complement (every spectrum with no ground-truth PSM) as one MGF per raw file, keeping the
``TITLE=Index=<spec_idx>`` convention so each tool's output still maps back to the AlphaNovo ``spec_idx``.
Exporting the complement rather than everything saves re-sequencing the 36% that is already done.

    uv run python -m experiments.immunopeptidomics.hla_1.export_unidentified_mgf \\
        --hdf $BENCH/hdf/<rawbase>.hdf
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import BENCH, GT_PARQUET
from experiments.immunopeptidomics.shared.hdf_to_mgf import export

MGF_DIR = f"{BENCH}/mgf_unidentified"

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    hdf: Path = typer.Option(..., help="Input SpecLib HDF for one raw file."),
    out_dir: Path = typer.Option(Path(MGF_DIR), help="Directory for the unidentified-spectra MGFs."),
    gt_parquet: str = typer.Option(GT_PARQUET, help="Ground truth defining which scans were identified."),
) -> None:
    """Write ``<rawbase>.mgf`` holding every spectrum of ``hdf`` that has no ground-truth PSM."""
    rawbase = hdf.stem
    gt = pd.read_parquet(gt_parquet, columns=["rawbase", "scan"])
    identified = set(gt.loc[gt["rawbase"] == rawbase, "scan"].astype(int))
    if not identified:
        raise ValueError(f"{rawbase} has no ground-truth scans; it was never searched, so nothing to compare")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_mgf = out_dir / f"{rawbase}.mgf"
    written = export(str(hdf), str(out_mgf), exclude=identified)
    logger.info(f"{rawbase}: wrote {written:,} unidentified spectra ({len(identified):,} identified) -> {out_mgf}")


if __name__ == "__main__":
    app()
