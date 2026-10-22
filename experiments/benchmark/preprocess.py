"""Convert labelled species MGFs to scoring-reference HDFs.

``nine-species`` reads the Wen and Noble balanced release (2024,
doi:10.1038/s41597-024-04068-4), preserving precursor fields, peaks and references.
Inference requires separate label-free inputs and acquisition metadata; this
conversion neither recovers missing windows nor removes training overlap.

``map_five_leaked_shards`` groups existing validation HDFs without rewriting or
filtering them. Dataset paths and cohorts come from the benchmark registry.
"""

import re
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import h5py
import typer

from alphanovo.utils.converters.mgf_to_speclib import MGFParser

app = typer.Typer(add_completion=False, help="Benchmark dataset-cell preprocessing.")


@app.callback()
def _main() -> None:
    """Benchmark dataset-cell preprocessing (keeps subcommand names explicit)."""


def hdf_rows(path: Path) -> int:
    """Return the number of spectra in a reference spectral-library HDF.

    Parameters
    ----------
    path : Path
        HDF containing the precursor sequence column.

    Returns
    -------
    int
        Number of spectra represented by the precursor sequence entries.
    """
    with h5py.File(path, "r") as handle:
        return int(handle["library/precursor_df/sequence"].shape[0])


def map_five_leaked_shards(validation_dir: Path) -> dict[str, list[Path]]:
    """Group ``*.hdf`` shard files in *validation_dir* by species prefix.

    Shard filenames follow the pattern ``<species>_<int>.hdf``. The trailing
    ``_<int>`` suffix is stripped to recover the species key.

    Parameters
    ----------
    validation_dir : Path
        Directory containing the five-species leaked validation HDF shards.

    Returns
    -------
    dict[str, list[Path]]
        Mapping from species name to the list of shard paths belonging to it.
    """
    pattern = re.compile(r"^(.+)_\d+$")
    groups: dict[str, list[Path]] = defaultdict(list)
    for shard in sorted(validation_dir.glob("*.hdf")):
        match = pattern.match(shard.stem)
        if match:
            groups[match.group(1)].append(shard)
    return dict(groups)


def mgf_to_hdf(mgf_path: Path, hdf_out: Path) -> Path:
    """Convert a labelled MGF into an AlphaNovo reference spectral-library HDF.

    Uses ``MGFParser.process_single_file`` with its default conversion settings.
    Precursor values, spectrum peaks, and peptide reference labels come from
    the MGF. When the converter's ``<stem>.hdf`` differs from ``hdf_out``, the
    result is renamed to the requested destination.

    Parameters
    ----------
    mgf_path : Path
        Path to the source MGF file.
    hdf_out : Path
        Desired path for the output HDF file.

    Returns
    -------
    Path
        Path to the written HDF file (equal to *hdf_out*).
    """
    hdf_out.parent.mkdir(parents=True, exist_ok=True)
    MGFParser.process_single_file(
        mgf_path,
        hdf_out.parent,
    )
    produced = hdf_out.parent / (mgf_path.stem + ".hdf")
    if produced != hdf_out:
        produced.rename(hdf_out)
    return hdf_out


@app.command("nine-species")
def nine_species_cell(
    mgf_dir: Path = typer.Argument(..., help="Directory of per-species MGF files to convert."),
    hdf_dir: Path = typer.Argument(..., help="Destination directory for the per-species HDF files."),
    *,
    skip_existing: Annotated[bool, typer.Option(help="Keep existing HDFs when retrying a conversion batch.")] = False,
) -> None:
    """Convert balanced nine-species MGFs to scoring-reference HDFs.

    Preserve source spectra and labels. Inference needs separately staged label-free
    inputs. Conversion failures propagate to Slurm and remove incomplete new HDFs.

    Parameters
    ----------
    mgf_dir : Path
        Source directory of labelled per-species MGF files.
    hdf_dir : Path
        Destination for reference HDFs with matching species stems.
    skip_existing : bool
        Keep existing HDFs when retrying a conversion batch.
    """
    mgfs = sorted(Path(mgf_dir).glob("*.mgf"))
    if not mgfs:
        raise typer.BadParameter(f"no .mgf files found in {mgf_dir}")
    for mgf_path in mgfs:
        out = Path(hdf_dir) / f"{mgf_path.stem}.hdf"
        existed = out.exists()
        if skip_existing and existed:
            typer.echo(f"skip {mgf_path.name}: {out} already exists")
            continue
        try:
            mgf_to_hdf(mgf_path, out)
        except Exception as error:
            typer.echo(f"Failed to convert {mgf_path} to {out}: {error}", err=True)
            if not existed:
                out.unlink(missing_ok=True)
            raise
        typer.echo(f"{mgf_path.name} -> {out}")


if __name__ == "__main__":
    app()
