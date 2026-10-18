"""Preprocessing helpers for benchmark dataset cells.

Covers two dataset cells:
- five_leaked: 74 pre-existing HDF shards named ``<species>_<int>.hdf``; this module groups them by species.
- nine_species: ships as MGF only; ``mgf_to_hdf`` converts it using the repo's
  existing ``MGFParser`` from ``alphanovo.utils.converters.mgf_to_speclib``.
"""

import re
from collections import defaultdict
from pathlib import Path

import h5py
import typer

from alphanovo.utils.converters.mgf_to_speclib import MGFParser

app = typer.Typer(add_completion=False, help="Benchmark dataset-cell preprocessing.")


@app.callback()
def _main() -> None:
    """Benchmark dataset-cell preprocessing (keeps subcommand names explicit)."""


def hdf_rows(path: Path) -> int:
    """Return the spectrum row count from a spectral-library HDF.

    Parameters
    ----------
    path : Path
        HDF containing the precursor sequence column.

    Returns
    -------
    int
        Number of precursor rows.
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
    """Convert a single MGF file to AlphaNovo HDF spectral-library format.

    Delegates to ``MGFParser.process_single_file`` from
    ``alphanovo.utils.converters.mgf_to_speclib``, which is the repo's existing
    MGF→HDF converter. The three candidates listed in the task brief
    (``preprocess_training_data.py``, ``convert_hdf_arrow.py``,
    ``filter_validation_data.py``) all operate on HDF input and do not perform
    MGF→HDF conversion.

    ``MGFParser.process_single_file`` saves the result as
    ``<output_folder>/<stem>.hdf``. When that path differs from *hdf_out*, the
    file is renamed to match the requested destination.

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
) -> None:
    """Convert every ``*.mgf`` in *mgf_dir* to ``<stem>.hdf`` in *hdf_dir*.

    The committed, reproducible entry point for ``nine_species`` HDF
    generation (review finding M3): it runs the same ``MGFParser`` the other
    cells use, so AlphaNovo's HDFs for this cell share conversion parameters
    with the rest of the suite. Fails loudly if the source dir has no MGFs.
    """
    mgfs = sorted(Path(mgf_dir).glob("*.mgf"))
    if not mgfs:
        raise typer.BadParameter(f"no .mgf files found in {mgf_dir}")
    for mgf_path in mgfs:
        out = Path(hdf_dir) / f"{mgf_path.stem}.hdf"
        mgf_to_hdf(mgf_path, out)
        typer.echo(f"{mgf_path.name} -> {out}")


if __name__ == "__main__":
    app()
