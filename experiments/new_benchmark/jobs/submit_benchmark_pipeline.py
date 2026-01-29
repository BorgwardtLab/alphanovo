#!/usr/bin/env python3
"""Submit benchmark pipeline jobs to Slurm.

This script orchestrates the full benchmark pipeline:
1. Convert RAW files to mzML (via msconvert in apptainer)
2. Convert mzML files to HDF (via alphanovo mzml_to_speclib)
3. Run TDA benchmark analysis on search results

Usage:
    uv run experiments/new_benchmark/submit_benchmark_pipeline.py submit-all \
        --raw-dir /path/to/raw_files \
        --output-dir /path/to/output \
        --search-results /path/to/search_results.hdf \
        --fasta /path/to/database.fasta
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

# Default paths for the Monodelphis benchmark
DEFAULT_RAW_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/data/monodelphis_benchmark/raw_data")
DEFAULT_OUTPUT_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/data/monodelphis_benchmark")
DEFAULT_SEARCH_RESULTS = Path(
    "/fs/pool/pool-hartout/Documents/Git/alphanovo/data/monodelphis_benchmark/search_results/Monodelphis_domestica.hdf"
)
DEFAULT_FASTA = Path(
    "/fs/pool/pool-hartout/Documents/Git/alphanovo/data/monodelphis_benchmark/7_uniprotkb_Monodelphis_domestica_2024_11_28.fasta"
)

# Slurm settings
DEFAULT_PARTITION = "p.hpcl8"
DEFAULT_TIME = "04:00:00"
DEFAULT_MEMORY = "32G"
DEFAULT_CPUS = 4

# Project root
PROJECT_ROOT = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo")


def submit_job(  # noqa: PLR0913
    job_script: str,
    job_name: str,
    output_dir: Path,
    partition: str = DEFAULT_PARTITION,
    time: str = DEFAULT_TIME,
    memory: str = DEFAULT_MEMORY,
    cpus: int = DEFAULT_CPUS,
    dependency: str | None = None,
) -> str:
    """Submit a job to Slurm and return the job ID.

    Parameters
    ----------
    job_script : str
        The bash script content to run.
    job_name : str
        Name of the job.
    output_dir : Path
        Directory for job output files.
    partition : str
        Slurm partition.
    time : str
        Time limit.
    memory : str
        Memory limit.
    cpus : int
        Number of CPUs.
    dependency : str | None
        Job dependency (e.g., "afterok:12345").

    Returns
    -------
    str
        The submitted job ID.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build sbatch command
    cmd = [
        "sbatch",
        f"--job-name={job_name}",
        f"--partition={partition}",
        f"--time={time}",
        f"--mem={memory}",
        f"--cpus-per-task={cpus}",
        f"--output={output_dir / f'{job_name}_%j.out'}",
        f"--error={output_dir / f'{job_name}_%j.err'}",
    ]

    if dependency:
        cmd.append(f"--dependency={dependency}")

    # Submit job
    result = subprocess.run(  # noqa: S603
        cmd,
        input=job_script,
        capture_output=True,
        text=True,
        check=True,
    )

    # Parse job ID from output like "Submitted batch job 12345"
    return result.stdout.strip().split()[-1]


def create_raw_to_mzml_script(
    raw_file: Path,
    output_dir: Path,
) -> str:
    """Create a job script for RAW to mzML conversion."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Converting {raw_file.name} to mzML"
        echo "Start time: $(date)"

        cd {PROJECT_ROOT}

        # Run conversion using apptainer/singularity
        uv run python experiments/new_benchmark/convert_raw_to_mzml.py convert \\
            --input-dir "{raw_file.parent}" \\
            --output-dir "{output_dir}" \\
            --pattern "{raw_file.name}"

        echo "Conversion complete"
        echo "End time: $(date)"
    """)


def create_mzml_to_hdf_script(
    mzml_file: Path,
    output_dir: Path,
) -> str:
    """Create a job script for mzML to HDF conversion."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Converting {mzml_file.name} to HDF"
        echo "Start time: $(date)"

        cd {PROJECT_ROOT}

        # Run mzML to HDF conversion
        uv run python -m alphanovo.utils.converters.mzml_to_speclib \\
            "{mzml_file}" \\
            --output "{output_dir}"

        echo "Conversion complete"
        echo "End time: $(date)"
    """)


def create_benchmark_script(
    search_results: Path,
    fasta: Path,
    output_dir: Path,
    target_fdr: float = 0.01,
) -> str:
    """Create a job script for benchmark analysis."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running TDA benchmark analysis"
        echo "Search results: {search_results}"
        echo "FASTA: {fasta}"
        echo "Target FDR: {target_fdr}"
        echo "Start time: $(date)"

        cd {PROJECT_ROOT}

        # Run benchmark
        uv run python experiments/new_benchmark/run_real_benchmark.py run \\
            --search-results "{search_results}" \\
            --fasta "{fasta}" \\
            --output-dir "{output_dir}" \\
            --enzymes "nonspecific" \\
            --fdr {target_fdr}

        echo "Benchmark complete"
        echo "End time: $(date)"
    """)


@app.command()
def submit_raw_to_mzml(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", "-r", help="Directory containing RAW files"),
    ] = DEFAULT_RAW_DIR,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for mzML files"),
    ] = DEFAULT_OUTPUT_DIR / "mzml_data",
    pattern: Annotated[
        str,
        typer.Option("--pattern", "-p", help="Glob pattern for RAW files"),
    ] = "*.raw",
    partition: Annotated[
        str,
        typer.Option("--partition", help="Slurm partition"),
    ] = DEFAULT_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Submit RAW to mzML conversion jobs."""
    raw_files = list(raw_dir.glob(pattern))

    if not raw_files:
        console.print(f"[red]No files matching '{pattern}' found in {raw_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Found {len(raw_files)} RAW files to convert[/cyan]")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"

    job_ids = []
    for raw_file in sorted(raw_files):
        # Skip if output already exists
        expected_output = output_dir / f"{raw_file.stem}.mzML"
        if expected_output.exists():
            console.print(f"[yellow]Skipping {raw_file.name} (output exists)[/yellow]")
            continue

        script = create_raw_to_mzml_script(raw_file, output_dir)
        job_name = f"raw2mzml_{raw_file.stem[:20]}"

        if dry_run:
            console.print(f"\n[bold]Job: {job_name}[/bold]")
            console.print(script)
        else:
            job_id = submit_job(
                script,
                job_name,
                log_dir,
                partition=partition,
                time="02:00:00",
                memory="16G",
                cpus=2,
            )
            job_ids.append(job_id)
            console.print(f"[green]Submitted {job_name}: {job_id}[/green]")

    if not dry_run and job_ids:
        console.print(f"\n[bold green]Submitted {len(job_ids)} jobs[/bold green]")
        console.print(f"Job IDs: {','.join(job_ids)}")


@app.command()
def submit_mzml_to_hdf(  # noqa: PLR0913
    mzml_dir: Annotated[
        Path,
        typer.Option("--mzml-dir", "-m", help="Directory containing mzML files"),
    ] = DEFAULT_OUTPUT_DIR / "mzml_data",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for HDF files"),
    ] = DEFAULT_OUTPUT_DIR / "hdf_data",
    pattern: Annotated[
        str,
        typer.Option("--pattern", "-p", help="Glob pattern for mzML files"),
    ] = "*.mzML",
    partition: Annotated[
        str,
        typer.Option("--partition", help="Slurm partition"),
    ] = DEFAULT_PARTITION,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="Job dependency (e.g., afterok:12345)"),
    ] = None,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Submit mzML to HDF conversion jobs."""
    mzml_files = list(mzml_dir.glob(pattern))

    if not mzml_files:
        console.print(f"[red]No files matching '{pattern}' found in {mzml_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Found {len(mzml_files)} mzML files to convert[/cyan]")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"

    job_ids = []
    for mzml_file in sorted(mzml_files):
        # Skip if output already exists
        expected_output = output_dir / f"{mzml_file.stem}.hdf"
        if expected_output.exists():
            console.print(f"[yellow]Skipping {mzml_file.name} (output exists)[/yellow]")
            continue

        script = create_mzml_to_hdf_script(mzml_file, output_dir)
        job_name = f"mzml2hdf_{mzml_file.stem[:20]}"

        if dry_run:
            console.print(f"\n[bold]Job: {job_name}[/bold]")
            console.print(script)
        else:
            job_id = submit_job(
                script,
                job_name,
                log_dir,
                partition=partition,
                time="01:00:00",
                memory="32G",
                cpus=4,
                dependency=dependency,
            )
            job_ids.append(job_id)
            console.print(f"[green]Submitted {job_name}: {job_id}[/green]")

    if not dry_run and job_ids:
        console.print(f"\n[bold green]Submitted {len(job_ids)} jobs[/bold green]")
        console.print(f"Job IDs: {','.join(job_ids)}")


@app.command()
def submit_benchmark(  # noqa: PLR0913
    search_results: Annotated[
        Path,
        typer.Option("--search-results", "-s", help="Path to search results HDF file"),
    ] = DEFAULT_SEARCH_RESULTS,
    fasta: Annotated[
        Path,
        typer.Option("--fasta", "-f", help="Path to FASTA file"),
    ] = DEFAULT_FASTA,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for benchmark results"),
    ] = DEFAULT_OUTPUT_DIR / "benchmark_output",
    target_fdr: Annotated[
        float,
        typer.Option("--fdr", help="Target FDR level"),
    ] = 0.01,
    partition: Annotated[
        str,
        typer.Option("--partition", help="Slurm partition"),
    ] = DEFAULT_PARTITION,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="Job dependency"),
    ] = None,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> None:
    """Submit benchmark analysis job."""
    script = create_benchmark_script(search_results, fasta, output_dir, target_fdr)
    job_name = "tda_benchmark"
    log_dir = output_dir / "logs"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        job_id = submit_job(
            script,
            job_name,
            log_dir,
            partition=partition,
            time="02:00:00",
            memory="64G",
            cpus=8,
            dependency=dependency,
        )
        console.print(f"[green]Submitted {job_name}: {job_id}[/green]")


@app.command()
def submit_all(  # noqa: PLR0913, PLR0915
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", "-r", help="Directory containing RAW files"),
    ] = DEFAULT_RAW_DIR,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Base output directory"),
    ] = DEFAULT_OUTPUT_DIR,
    search_results: Annotated[
        Path,
        typer.Option("--search-results", "-s", help="Path to search results HDF file"),
    ] = DEFAULT_SEARCH_RESULTS,
    fasta: Annotated[
        Path,
        typer.Option("--fasta", "-f", help="Path to FASTA file"),
    ] = DEFAULT_FASTA,
    target_fdr: Annotated[
        float,
        typer.Option("--fdr", help="Target FDR level"),
    ] = 0.01,
    partition: Annotated[
        str,
        typer.Option("--partition", help="Slurm partition"),
    ] = DEFAULT_PARTITION,
    skip_conversion: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--skip-conversion", help="Skip RAW/mzML conversion, run benchmark only"),
    ] = False,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Submit the full benchmark pipeline.

    This command:
    1. Submits RAW to mzML conversion jobs (unless --skip-conversion)
    2. Submits mzML to HDF conversion jobs (dependent on step 1)
    3. Submits TDA benchmark analysis (can run immediately on existing search results)
    """
    mzml_dir = output_dir / "mzml_data"
    hdf_dir = output_dir / "hdf_data"
    benchmark_dir = output_dir / "benchmark_output"

    console.print("[bold cyan]Benchmark Pipeline Submission[/bold cyan]")
    console.print(f"  RAW directory: {raw_dir}")
    console.print(f"  Output directory: {output_dir}")
    console.print(f"  Search results: {search_results}")
    console.print(f"  FASTA: {fasta}")
    console.print(f"  Target FDR: {target_fdr}")
    console.print()

    if not skip_conversion:
        # Step 1: RAW to mzML
        console.print("\n[bold]Step 1: RAW to mzML conversion[/bold]")
        raw_files = list(raw_dir.glob("*.raw"))
        console.print(f"Found {len(raw_files)} RAW files")

        raw_job_ids = []
        mzml_dir.mkdir(parents=True, exist_ok=True)
        log_dir = mzml_dir / "logs"

        for raw_file in sorted(raw_files):
            expected_output = mzml_dir / f"{raw_file.stem}.mzML"
            if expected_output.exists():
                console.print(f"  [yellow]Skip {raw_file.name} (exists)[/yellow]")
                continue

            script = create_raw_to_mzml_script(raw_file, mzml_dir)
            job_name = f"raw2mzml_{raw_file.stem[:20]}"

            if dry_run:
                console.print(f"  [dim]Would submit: {job_name}[/dim]")
            else:
                job_id = submit_job(
                    script, job_name, log_dir, partition=partition, time="02:00:00", memory="16G", cpus=2
                )
                raw_job_ids.append(job_id)
                console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")

        # Step 2: mzML to HDF (dependent on raw conversion)
        console.print("\n[bold]Step 2: mzML to HDF conversion[/bold]")
        dependency = f"afterok:{':'.join(raw_job_ids)}" if raw_job_ids else None

        hdf_dir.mkdir(parents=True, exist_ok=True)
        log_dir = hdf_dir / "logs"
        hdf_job_ids = []

        for raw_file in sorted(raw_files):
            mzml_file = mzml_dir / f"{raw_file.stem}.mzML"
            expected_output = hdf_dir / f"{raw_file.stem}.hdf"

            if expected_output.exists():
                console.print(f"  [yellow]Skip {mzml_file.name} (exists)[/yellow]")
                continue

            script = create_mzml_to_hdf_script(mzml_file, hdf_dir)
            job_name = f"mzml2hdf_{raw_file.stem[:20]}"

            if dry_run:
                console.print(f"  [dim]Would submit: {job_name} (depends on raw conversion)[/dim]")
            else:
                job_id = submit_job(
                    script,
                    job_name,
                    log_dir,
                    partition=partition,
                    time="01:00:00",
                    memory="32G",
                    cpus=4,
                    dependency=dependency,
                )
                hdf_job_ids.append(job_id)
                console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")

    # Step 3: Benchmark analysis (on search results - can run immediately)
    console.print("\n[bold]Step 3: TDA Benchmark Analysis[/bold]")
    script = create_benchmark_script(search_results, fasta, benchmark_dir, target_fdr)
    job_name = "tda_benchmark"
    log_dir = benchmark_dir / "logs"

    if dry_run:
        console.print(f"  [dim]Would submit: {job_name}[/dim]")
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        job_id = submit_job(script, job_name, log_dir, partition=partition, time="02:00:00", memory="64G", cpus=8)
        console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")

    console.print("\n[bold green]Pipeline submitted![/bold green]")


@app.command()
def status() -> None:
    """Check status of submitted jobs."""
    import getpass

    result = subprocess.run(  # noqa: S603
        ["squeue", "-u", getpass.getuser(), "--format=%i %j %T %M %l"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    console.print(result.stdout)


def main() -> None:
    """Run the CLI application."""
    app()


if __name__ == "__main__":
    main()
