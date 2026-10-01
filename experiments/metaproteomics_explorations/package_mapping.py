"""Map all augmented-search identifications with the existing package matchers."""

from pathlib import Path

import typer

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import (
    package_mapping_queries,
    package_mapping_reduce,
    package_mapping_shared,
)
from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
DEFAULT_OUTPUT = OUTPUT_ROOT / "package_mapping"
DEFAULT_PREPARATION = OUTPUT_ROOT / "anchor_mapping_anplus/mapping/preparation.json"
DEFAULT_ORIGINAL = Path("/fs/pool/pool-mann-projects/Lebedev/metaproteomics/uhgp_root")


def _configure_stage(output: Path, stage: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.parent / f"{output.name}.{stage}.log")


@app.command()
def prepare(
    output: Path = typer.Option(DEFAULT_OUTPUT / "preparation"),
    anplus_preparation: Path = typer.Option(DEFAULT_PREPARATION),
    original_root: Path = typer.Option(DEFAULT_ORIGINAL),
    progress_seconds: float = typer.Option(60.0, min=1.0),
) -> None:
    """Prepare every catalogue and appended observation from the augmented search.

    Parameters
    ----------
    output : pathlib.Path
        Fresh preparation directory under an ignored output root.
    anplus_preparation : pathlib.Path
        Completed spectrum-evidence preparation manifest, used read-only.
    original_root : pathlib.Path
        Immutable experiment root binding the catalogue references.
    progress_seconds : float
        Minimum interval between periodic progress messages.
    """
    _configure_stage(output, "prepare")
    package_mapping_queries.prepare(anplus_preparation, original_root, output, progress_seconds=progress_seconds)


@app.command()
def scan(  # noqa: PLR0913
    workers: int = typer.Option(..., min=1),
    prepared: Path = typer.Option(DEFAULT_OUTPUT / "preparation"),
    output: Path = typer.Option(DEFAULT_OUTPUT / "scan"),
    partitions: int = typer.Option(2560, min=1),
    chunk_residues: int = typer.Option(67_108_864, min=1),
    progress_seconds: float = typer.Option(60.0, min=1.0),
    selected_partition: list[int] | None = typer.Option(None, min=0),
) -> None:
    """Search every reference with package query indices shared across workers.

    Parameters
    ----------
    workers : int
        Bounded process count, with workers bound to allocated logical CPUs.
    prepared : pathlib.Path
        Completed package-query preparation directory.
    output : pathlib.Path
        Scan directory; compatible completed partitions may be resumed.
    partitions : int
        Maximum partitions per reference; small references use fewer partitions.
    chunk_residues : int
        Residue budget per complete-record reference chunk.
    progress_seconds : float
        Minimum interval between aggregated progress messages.
    selected_partition : list of int or None
        Explicit partition subset for an incomplete resource probe, not attribution.
    """
    _configure_stage(output, "scan")
    package_mapping_shared.scan(
        prepared,
        output,
        workers=workers,
        partitions=partitions,
        chunk_residues=chunk_residues,
        progress_seconds=progress_seconds,
        selected_partitions=selected_partition,
    )


@app.command()
def reduce(
    prepared: Path = typer.Option(DEFAULT_OUTPUT / "preparation"),
    scan_output: Path = typer.Option(DEFAULT_OUTPUT / "scan"),
    output: Path = typer.Option(DEFAULT_OUTPUT / "reduction"),
    progress_seconds: float = typer.Option(60.0, min=1.0),
) -> None:
    """Attribute all augmented-search observations and distinct peptides.

    Parameters
    ----------
    prepared : pathlib.Path
        Completed package-query preparation directory.
    scan_output : pathlib.Path
        Complete, provenance-bound reference scan directory.
    output : pathlib.Path
        Fresh directory for owner outcomes, peptide attribution and memberships.
    progress_seconds : float
        Minimum interval between periodic reduction progress messages.
    """
    _configure_stage(output, "reduce")
    package_mapping_reduce.reduce(prepared, scan_output, output, progress_seconds=progress_seconds)


if __name__ == "__main__":
    app()
