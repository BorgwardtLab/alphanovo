"""Find peptide sequences missing from an experimental FASTA."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from huggingface_hub import hf_hub_download

from alphanovo.discovery.database import (
    CATALOGUE_RANKING,
    Collection,
    cache_root,
    checksum,
    fasta_records,
    human_fasta,
    install,
    report_path,
)
from alphanovo.discovery.index import build_index, read_manifest
from alphanovo.discovery.report import match_fasta, select_predictions, write_report
from alphanovo.utils.fasta_mapping import read_reference_records
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(no_args_is_help=True)
db = typer.Typer(no_args_is_help=True)
index = typer.Typer(no_args_is_help=True)
app.add_typer(db, name="db", help="Manage local reference collections.")
app.add_typer(index, name="index", help="Build a reusable FASTA index.")

FASTA = typer.Option("--fasta", exists=True, dir_okay=False, help="Repeat for multiple FASTAs.")
MODEL_REVISION = "cf86cb605d4497d0f0ad978373215d25d3b3b799"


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
def build(fasta: Annotated[list[Path], FASTA], output: Annotated[Path, typer.Option("--output")]) -> None:
    """Index local FASTAs in a new directory. No network access is required."""
    files = {path.name: path for path in fasta}
    if len(files) != len(fasta):
        raise typer.BadParameter("Use distinct FASTA filenames for the source labels")
    build_index(output, fasta_records(files), {name: checksum(path) for name, path in files.items()})
    typer.echo(output)


def _checkpoint() -> Path:
    local = Path("checkpoints/alphanovo.ckpt")
    if local.is_file():
        return local
    return Path(hf_hub_download("MannLabs/alphanovo", "alphanovo.ckpt", revision=MODEL_REVISION))


def _predict(path: Path, checkpoint: Path, output: Path) -> None:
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
    name = search.name.lower().removesuffix(".gz")
    delimiter = "\t" if name.endswith((".tsv", ".txt")) else ","
    try:
        table = pd.read_csv(
            search,
            sep=delimiter,
            usecols=lambda column: column in ("sequence", "Sequence", "Reverse"),
            keep_default_na=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise typer.BadParameter(f"Empty search file: {search}", param_hint="--search") from exc
    columns = table.columns.intersection(["sequence", "Sequence"])
    if len(columns) != 1:
        raise typer.BadParameter(
            "Supply exactly one unmodified 'sequence' or 'Sequence' column.", param_hint="--search"
        )
    if "Reverse" in table:
        table = table[table["Reverse"] != "+"]
    return set(table[columns[0]].map(normalize_peptide_sequence))


def _report_options(
    fasta: list[Path], indexes: list[str], rank: list[str], search: Path | None, predicted_error: float
) -> list[str]:
    options = [] if fasta else ["--human"]
    for path in fasta:
        options.extend(["--fasta", str(path)])
    for name in indexes:
        options.extend(["--index", name])
    for catalogue in rank:
        options.extend(["--rank", catalogue])
    if search is not None:
        options.extend(["--search", str(search)])
    return [*options, "--predicted-error", str(predicted_error)]


def _rerun_directory(output: Path) -> Path:
    base = output.parent / f"{output.name or 'discovery'}-rerun"
    destination = base
    number = 2
    while destination.exists(follow_symlinks=False):
        destination = base.with_name(f"{base.name}-{number}")
        number += 1
    return destination


def _check_output(
    output: Path, inputs: list[Path], acquisitions: dict[Path, Path], checkpoint: Path | None, options: list[str]
) -> None:
    if not output.exists(follow_symlinks=False) or (output.is_dir() and not any(output.iterdir())):
        return

    reusable: dict[Path, Path] = {}
    for path, prediction in acquisitions.items():
        for candidate in (prediction, prediction.with_suffix(".csv.gz")):
            if candidate.is_file() and candidate.stat().st_size:
                reusable[path] = candidate
                break
    if len(acquisitions) == len(inputs) and not reusable:
        raise typer.BadParameter(
            f"Choose an empty output directory. No matching predictions found in {output}.", param_hint="--output"
        )

    command = ["alphanovo", "discover", *(str(reusable.get(path, path)) for path in inputs), *options]
    typer.echo(f"Choose an empty output directory. {output} already exists.", err=True)
    if len(reusable) < len(acquisitions):
        if checkpoint is not None:
            command.extend(["--checkpoint", str(checkpoint)])
        typer.echo("This command reuses saved predictions and runs inference for the remaining acquisitions.", err=True)
    else:
        typer.echo("This command reuses the saved predictions and skips inference.", err=True)
    typer.echo(shlex.join([*command, "--output", str(_rerun_directory(output))]), err=True)
    raise typer.Exit(code=2)


@app.command()
def discover(  # noqa: PLR0913 - CLI options
    inputs: Annotated[
        list[Path], typer.Argument(exists=True, help="DDA acquisitions or AlphaNovo predictions (.csv or .csv.gz).")
    ],
    *,
    fasta: Annotated[list[Path] | None, FASTA] = None,
    human: Annotated[bool, typer.Option("--human", help="Use the primary UniProt human proteome.")] = False,
    output: Annotated[Path, typer.Option()] = Path("discovery"),
    checkpoint: Annotated[
        Path | None,
        typer.Option(help="Model weights. Defaults to checkpoints/alphanovo.ckpt or the cached Hugging Face model."),
    ] = None,
    indexes: Annotated[
        list[str] | None, typer.Option("--index", help="Collection name or index directory. Repeat to combine.")
    ] = None,
    search: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="CSV or TSV/TXT with sequence or Sequence. MaxQuant Reverse '+' rows are excluded. Gzip supported.",
        ),
    ] = None,
    predicted_error: Annotated[float, typer.Option(min=0, max=1)] = 0.05,
    rank: Annotated[
        list[str] | None,
        typer.Option(help="Catalogue to list first for peptides found in several. Repeat in order of preference."),
    ] = None,
) -> None:
    """Compare DDA data or predictions with --human or --fasta. Download missing references and weights on first use."""
    if human == bool(fasta):
        raise typer.BadParameter("Choose either --human or --fasta PATH.")
    acquisitions = {
        path: output / path.stem / f"{path.stem}_predictions.csv"
        for path in inputs
        if not path.name.lower().endswith((".csv", ".csv.gz"))
    }
    if len({path.resolve() for path in inputs}) != len(inputs):
        raise typer.BadParameter("Each input may be supplied only once")
    if len({path.stem for path in acquisitions}) != len(acquisitions):
        raise typer.BadParameter("Use distinct DDA acquisition names")
    names = indexes or (["default"] if acquisitions else [])
    options = _report_options(fasta or [], names, rank or [], search, predicted_error)
    _check_output(output, inputs, acquisitions, checkpoint, options)
    if acquisitions and checkpoint is not None and not checkpoint.is_file():
        raise typer.BadParameter("DDA input needs --checkpoint pointing to the AlphaNovo weights")
    reported = _search_peptides(search) if search else None
    fasta = fasta or [human_fasta()]
    labels = {path: report_path(path) for path in fasta}
    reference = {(labels[path], header): sequence for path, _, header, sequence in read_reference_records(fasta)}
    reference_hashes = {str(label): checksum(path) for path, label in labels.items()}
    directories = _indexes(names)
    ranking = _ranking(rank or [], directories)
    output.mkdir(parents=True, exist_ok=True)
    if acquisitions:
        weights = checkpoint or _checkpoint()
        for path, prediction in acquisitions.items():
            _predict(path, weights, prediction.parent)
    predictions = [acquisitions.get(path, path) for path in inputs]
    accepted, cutoff = select_predictions(predictions, predicted_error)
    matches = match_fasta(accepted, reference)
    if not directories and matches.eligible:
        directories = _indexes(["default"])
    write_report(accepted, matches, directories, output, reported, ranking)
    metadata: dict[str, object] = {
        "reference_sha256": reference_hashes,
        "predicted_error": predicted_error,
        "score_cutoff": cutoff,
        "catalogue_ranking": ranking,
        "indexes": {str(report_path(path)): read_manifest(path) for path in directories},
    }
    if acquisitions:
        metadata["checkpoint_sha256"] = checksum(weights)
    (output / "indexes.json").write_text(json.dumps(metadata, indent=2))
