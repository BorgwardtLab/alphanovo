"""Find peptide sequences missing from an experimental FASTA."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from alphanovo.discovery.database import Collection, cache_root, checksum, fasta_records, install
from alphanovo.discovery.index import build_index
from alphanovo.discovery.report import select_predictions, write_report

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
    if not checkpoint.is_file():
        raise typer.BadParameter("DDA input needs --checkpoint pointing to the AlphaNovo weights")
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
) -> None:
    """Explain reference misses of at least ten residues. Downloads the default collection on first use."""
    if len({path.stem for path in inputs}) != len(inputs):
        raise typer.BadParameter("Use distinct acquisition names")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise typer.BadParameter("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    predictions = [_predict(path, checkpoint, output / path.stem) for path in inputs]
    accepted = select_predictions(predictions, predicted_error)
    directories = []
    for name in indexes or []:
        directory = install(Collection(name)) if name in Collection else Path(name)
        if not (directory / "manifest.json").is_file():
            raise typer.BadParameter(f"No discovery index at {directory}")
        if directory.resolve() not in directories:
            directories.append(directory.resolve())
    write_report(accepted, fasta, directories, output, search)
