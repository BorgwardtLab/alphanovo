"""Reduce immutable mapping files with bounded native Arrow workers."""

import os
from pathlib import Path

import typer

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scanner

app = typer.Typer(add_completion=False, no_args_is_help=True)
OUTPUT_NAMES = ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet")
_ingest = serial._ingest
_factor = serial._factor
_write_outputs = serial._write_outputs
_execute = serial._execute
GROUP_SCHEMA = serial.GROUP_SCHEMA


def reduce(  # noqa: PLR0913 -- explicit bounded scientific stages
    prepared: Path,
    scan_output: Path,
    output: Path,
    *,
    scratch_root: Path,
    threads: int,
    memory_gb: int,
    progress_seconds: float = 60,
) -> dict:
    """Reduce complete mapping files with an explicit native CPU and memory budget."""
    topology = scanner._topology(threads)
    old_affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, set(topology["worker_cpus"]))
        return serial.reduce(
            prepared,
            scan_output,
            output,
            progress_seconds,
            memory_gb=memory_gb,
            scratch_root=scratch_root,
            threads=threads,
        )
    finally:
        os.sched_setaffinity(0, old_affinity)


@app.command()
def main(  # noqa: PLR0913 -- explicit bounded scientific stages
    prepared: Path = typer.Option(...),
    scan_output: Path = typer.Option(...),
    output: Path = typer.Option(...),
    scratch_root: Path = typer.Option(...),
    threads: int = typer.Option(..., min=1),
    memory_gb: int = typer.Option(..., min=1),
    progress_seconds: float = typer.Option(60, min=1),
) -> None:
    """Run native file reduction and retain final Parquet outputs with provenance."""
    configure_logging(output.parent / f"{output.name}.reduce.log")
    reduce(
        prepared,
        scan_output,
        output,
        scratch_root=scratch_root,
        threads=threads,
        memory_gb=memory_gb,
        progress_seconds=progress_seconds,
    )


if __name__ == "__main__":
    app()
