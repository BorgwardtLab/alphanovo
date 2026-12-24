"""Find peptide sequences missing from an experimental FASTA."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from alphanovo.discovery.database import CATALOGUE_RANKING, Collection, cache_root, checksum, fasta_records, install
from alphanovo.discovery.index import MIN_LENGTH, build_index, read_manifest
from alphanovo.discovery.report import reference_misses, select_predictions, write_report
from alphanovo.utils.fasta_mapping import load_reference_fasta
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(no_args_is_help=True)
db = typer.Typer(no_args_is_help=True)
index = typer.Typer(no_args_is_help=True)
app.add_typer(db, name="db", help="Manage local reference collections.")
app.add_typer(index, name="index", help="Build a reusable FASTA index.")

Fastas = Annotated[list[Path], typer.Option("--fasta", exists=True, dir_okay=False, help="Repeat for multiple FASTAs.")]


@db.command("install")
def install_database(collection: Annotated[Collection, typer.Argument()] = Collection.DEFAULT) -> None:
    """Download and index a collection once. Full UniProtKB requires substantial disk space."""
    typer.echo(install(collection))


@db.command("update")
def update_database(collection: Annotated[Collection, typer.Argument()] = Collection.DEFAULT) -> None:
    """Install the latest release, retaining older versions for reproducibility."""
    typer.echo(install(collection, update=True))


@db.command("list")
def list_databases() -> None:
    """Show the active version of each collection without accessing the network."""
    for collection in Collection:
        root = cache_root() / collection
        pointer = root / "current"
        location = root / pointer.read_text().strip() if pointer.exists() else "not installed"
        typer.echo(f"{collection}\t{location}")


@index.command("build")
def build(fasta: Fastas, output: Annotated[Path, typer.Option("--output")]) -> None:
    """Index local FASTAs in a new directory. No network access is required."""
    files = {path.name: path for path in fasta}
    if len(files) != len(fasta):
        raise typer.BadParameter("Use distinct FASTA filenames for the source labels")
    build_index(output, fasta_records(files), {name: checksum(path) for name, path in files.items()})
    typer.echo(output)


def _predict(path: Path, checkpoint: Path, output: Path) -> Path:
    if path.suffix.lower() == ".csv":
        return path
    # Keep model imports and accelerator state out of the database and CSV commands.
    command = [
        sys.executable,
        "-m",
        "alphanovo.cli.inference",
        f"inference.peak_path={json.dumps(str(path.resolve()), ensure_ascii=False)}",
        f"inference.model.checkpoint={json.dumps(str(checkpoint.resolve()), ensure_ascii=False)}",
        f"inference.output_path={json.dumps(str(output.resolve()), ensure_ascii=False)}",
        "hydra.run.dir=${inference.output_path}",
    ]
    if path.suffix.lower() == ".mgf":
        command.append("inference.precursor_match_mode=ppm")
    subprocess.run(command, check=True)  # noqa: S603 - fixed module and argument names, no shell
    return output / f"{path.stem}_predictions.csv"


def _indexes(names: list[str]) -> list[Path]:
    directories = []
    for name in names:
        directory = install(Collection(name)) if name in Collection else Path(name)
        if not (directory / "manifest.json").is_file():
            raise typer.BadParameter(f"No discovery index at {directory}")
        read_manifest(directory)
        if directory.resolve() not in directories:
            directories.append(directory.resolve())
    return directories


def _ranking(preferred: list[str], directories: list[Path]) -> list[str]:
    """Put the preferred catalogues first and keep the suggested order for the rest."""
    # Indexes built from local FASTAs label each hit by filename; collections use the built-in names.
    collections = cache_root().resolve()
    local = {
        name
        for directory in directories
        if not directory.is_relative_to(collections)
        for name in read_manifest(directory)["sources"]
    }
    if unknown := set(preferred) - set(CATALOGUE_RANKING) - local:
        raise typer.BadParameter(f"Unknown catalogues {sorted(unknown)}. Known: {[*CATALOGUE_RANKING, *sorted(local)]}")
    if len(set(preferred)) != len(preferred):
        raise typer.BadParameter("Name each catalogue once in --rank")
    return [*preferred, *(name for name in CATALOGUE_RANKING if name not in preferred)]


def _search_peptides(search: Path) -> set[str]:
    delimiter = "\t" if search.name.lower().endswith((".tsv", ".tsv.gz")) else ","
    try:
        table = pd.read_csv(search, sep=delimiter, usecols=["sequence"], keep_default_na=False)
    except ValueError as exc:
        raise typer.BadParameter("Search results need an unmodified 'sequence' column") from exc
    return set(table.sequence.map(normalize_peptide_sequence))


@app.command()
def discover(  # noqa: PLR0913 - CLI options
    inputs: Annotated[list[Path], typer.Argument(exists=True, help="DDA acquisitions or AlphaNovo prediction CSVs.")],
    fasta: Fastas,
    output: Annotated[Path, typer.Option()] = Path("discovery"),
    checkpoint: Annotated[Path, typer.Option()] = Path("checkpoints/alphanovo.ckpt"),
    indexes: Annotated[
        list[str] | None, typer.Option("--index", help="Collection name or index directory. Repeat to combine.")
    ] = None,
    search: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Filtered search results with a sequence column.")
    ] = None,
    predicted_error: Annotated[float, typer.Option(min=0, max=1)] = 0.05,
    rank: Annotated[
        list[str] | None,
        typer.Option(help="Catalogue to list first for peptides found in several. Repeat in order of preference."),
    ] = None,
) -> None:
    """Explain reference misses of at least ten residues. Downloads the default collection on first use."""
    acquisitions = [path for path in inputs if path.suffix.lower() != ".csv"]
    if len({path.resolve() for path in inputs}) != len(inputs):
        raise typer.BadParameter("Each input may be supplied only once")
    if len({path.stem for path in acquisitions}) != len(acquisitions):
        raise typer.BadParameter("Use distinct DDA acquisition names")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise typer.BadParameter(
            "Choose an empty output directory. Reuse any finished *_predictions.csv files as inputs."
        )
    if acquisitions and not checkpoint.is_file():
        raise typer.BadParameter("DDA input needs --checkpoint pointing to the AlphaNovo weights")
    reference = load_reference_fasta(fasta)
    reference_hashes = {str(path): checksum(path) for path in fasta}
    reported = _search_peptides(search) if search else None
    directories = _indexes(indexes or (["default"] if acquisitions else []))
    ranking = _ranking(rank or [], directories)
    output.mkdir(parents=True, exist_ok=True)
    predictions = [_predict(path, checkpoint, output / path.stem) for path in inputs]
    accepted, cutoff = select_predictions(predictions, predicted_error)
    missing = reference_misses(accepted, reference)
    if not directories and any(len(p) >= MIN_LENGTH for p in missing):
        directories = _indexes(["default"])
    write_report(accepted, missing, directories, output, reported, ranking)
    metadata = {
        "reference_sha256": reference_hashes,
        "predicted_error": predicted_error,
        "score_cutoff": cutoff,
        "catalogue_ranking": ranking,
        "indexes": {str(path): read_manifest(path) for path in directories},
    }
    (output / "indexes.json").write_text(json.dumps(metadata, indent=2))
