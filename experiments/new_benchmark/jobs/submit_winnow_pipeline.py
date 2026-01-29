#!/usr/bin/env python3
"""Submit Winnow FDR estimation pipeline jobs to Slurm.

Winnow performs confidence calibration and FDR estimation for de novo peptide
sequencing predictions (e.g., from InstaNovo) and search engine results.

This pipeline supports:
1. Converting HDF spectral data to Parquet format
2. Converting search engine results (HDF) to InstaNovo-compatible format
3. Running Winnow scoring on both InstaNovo and search engine predictions

Usage:
    # Score InstaNovo predictions
    uv run experiments/new_benchmark/submit_winnow_pipeline.py score-instanovo --dry-run

    # Score search engine results
    uv run experiments/new_benchmark/submit_winnow_pipeline.py score-search-engine --dry-run

    # Run full benchmark (both)
    uv run experiments/new_benchmark/submit_winnow_pipeline.py score-all --dry-run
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

# Base paths
REPO_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark")
INSTANOVO_DIR = Path("/fs/pool/pool-hartout/Documents/Git/Instanovo")

# Monodelphis benchmark paths
MONODELPHIS_DIR = REPO_DIR / "monodelphis"
SPECTRA_HDF_DIR = MONODELPHIS_DIR / "hdf"
SEARCH_SPECLIB_DIR = MONODELPHIS_DIR / "search_speclib"
WINNOW_OUTPUT_DIR = MONODELPHIS_DIR / "winnow_results"
PREPARED_DIR = MONODELPHIS_DIR / "winnow_prepared"
LOGS_DIR = MONODELPHIS_DIR / "logs"

# InstaNovo paths - use the same mzML files that InstaNovo used for predictions
INSTANOVO_MZML_DIR = INSTANOVO_DIR / "monodelphis" / "mzml"
INSTANOVO_PREDICTIONS = INSTANOVO_DIR / "monodelphis" / "predictions" / "instanovo_predictions.csv"

# Slurm partitions
CPU_PARTITION = "p.hpcl94c"
GPU_PARTITION = "p.hpcl94g"


def submit_job(  # noqa: PLR0913
    job_script: str,
    job_name: str,
    log_dir: Path,
    partition: str,
    time: str,
    memory: str,
    cpus: int,
    gpus: int = 0,
    dependency: str | None = None,
) -> str:
    """Submit a job to Slurm and return the job ID."""
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "sbatch",
        f"--job-name={job_name}",
        f"--partition={partition}",
        f"--time={time}",
        f"--mem={memory}",
        f"--cpus-per-task={cpus}",
        f"--output={log_dir / f'{job_name}_%j.out'}",
        f"--error={log_dir / f'{job_name}_%j.err'}",
    ]

    if gpus > 0:
        cmd.append(f"--gres=gpu:{gpus}")

    if dependency:
        cmd.append(f"--dependency={dependency}")

    result = subprocess.run(  # noqa: S603
        cmd,
        input=job_script,
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip().split()[-1]


def create_prepare_spectra_script(
    hdf_dir: Path,
    output_parquet: Path,
) -> str:
    """Create script to convert HDF spectral data to Parquet for Winnow."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Converting HDF spectra to Parquet for Winnow"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"

        HDF_DIR="{hdf_dir}"
        OUTPUT_FILE="{output_parquet}"

        echo "Input directory: $HDF_DIR"
        echo "Output file: $OUTPUT_FILE"

        # List input files
        echo ""
        echo "Input HDF files:"
        ls -la "$HDF_DIR"/*.hdf 2>/dev/null | head -10

        mkdir -p "$(dirname "$OUTPUT_FILE")"

        cd {REPO_DIR}

        # Use our winnow_scoring utility to merge and convert
        uv run python experiments/new_benchmark/winnow_scoring.py merge-spectra "$HDF_DIR" "$OUTPUT_FILE"

        echo ""
        echo "Conversion complete"
        if [ -f "$OUTPUT_FILE" ]; then
            echo "Output file stats:"
            ls -lh "$OUTPUT_FILE"
        else
            echo "ERROR: Output file not created"
            exit 1
        fi

        echo "End time: $(date)"
    """)


def create_convert_search_results_script(
    search_hdf: Path,
    output_csv: Path,
) -> str:
    """Create script to convert search engine HDF to InstaNovo-compatible CSV."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Converting search engine results to Winnow format"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"

        SEARCH_HDF="{search_hdf}"
        OUTPUT_CSV="{output_csv}"

        echo "Input HDF: $SEARCH_HDF"
        echo "Output CSV: $OUTPUT_CSV"

        mkdir -p "$(dirname "$OUTPUT_CSV")"

        cd {REPO_DIR}

        # Use our winnow_scoring utility to convert
        uv run python experiments/new_benchmark/winnow_scoring.py convert-search "$SEARCH_HDF" "$OUTPUT_CSV"

        echo ""
        echo "Conversion complete"
        if [ -f "$OUTPUT_CSV" ]; then
            echo "Output file stats:"
            wc -l "$OUTPUT_CSV"
            head -3 "$OUTPUT_CSV"
        else
            echo "ERROR: Output file not created"
            exit 1
        fi

        echo "End time: $(date)"
    """)


def create_winnow_predict_script(  # noqa: PLR0913
    predictions_path: Path,
    spectra_path: Path,
    output_dir: Path,
    fdr_threshold: float = 0.01,
    model_name: str = "InstaDeepAI/winnow-general-model",
    label: str = "predictions",
) -> str:
    """Create job script for Winnow FDR estimation."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running Winnow FDR estimation for {label}"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"

        # Check for GPU
        if command -v nvidia-smi &> /dev/null; then
            echo "GPU info:"
            nvidia-smi
        fi

        PREDICTIONS_FILE="{predictions_path}"
        SPECTRA_FILE="{spectra_path}"
        OUTPUT_DIR="{output_dir}"
        FDR_THRESHOLD="{fdr_threshold}"

        mkdir -p "$OUTPUT_DIR"

        echo "Input predictions: $PREDICTIONS_FILE"
        echo "Input spectra: $SPECTRA_FILE"
        echo "Output directory: $OUTPUT_DIR"
        echo "FDR threshold: $FDR_THRESHOLD"

        # Verify input files exist
        if [ ! -f "$PREDICTIONS_FILE" ]; then
            echo "ERROR: Predictions file not found: $PREDICTIONS_FILE"
            exit 1
        fi

        if [ ! -f "$SPECTRA_FILE" ]; then
            echo "ERROR: Spectra file not found: $SPECTRA_FILE"
            exit 1
        fi

        echo ""
        echo "Predictions file info:"
        wc -l "$PREDICTIONS_FILE"
        head -3 "$PREDICTIONS_FILE"

        echo ""
        echo "Running Winnow predict..."

        cd {REPO_DIR}/experiments/new_benchmark

        # Run Winnow using our wrapper script
        uv run python run_winnow.py instanovo \\
            --predictions "$PREDICTIONS_FILE" \\
            --spectra "$SPECTRA_FILE" \\
            --output "$OUTPUT_DIR" \\
            --fdr "$FDR_THRESHOLD" \\
            --model "{model_name}"

        echo ""
        echo "Winnow prediction complete"
        echo "Output files:"
        ls -la "$OUTPUT_DIR"

        echo ""
        echo "End time: $(date)"
    """)


@app.command()
def prepare_spectra(
    hdf_dir: Annotated[
        Path,
        typer.Option("--hdf-dir", "-i", help="Directory containing HDF spectral files"),
    ] = SPECTRA_HDF_DIR,
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output Parquet file path"),
    ] = PREPARED_DIR / "spectra.parquet",
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition"),
    ] = CPU_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Convert HDF spectral data to Parquet format for Winnow."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    script = create_prepare_spectra_script(hdf_dir, output_path)
    job_name = "winnow_prep_spectra"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="04:00:00",
        memory="64G",
        cpus=4,
    )
    console.print(f"[green]Submitted {job_name}: {job_id}[/green]")
    return job_id


@app.command()
def prepare_search_results(
    search_hdf: Annotated[
        Path,
        typer.Option("--search-hdf", "-i", help="HDF file with search engine results"),
    ] = SEARCH_SPECLIB_DIR / "7_uniprotkb_Monodelphis_domestica_psm_tsv_5_batch_0.hdf",
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output CSV file path"),
    ] = PREPARED_DIR / "search_engine_predictions.csv",
    partition: Annotated[
        str,
        typer.Option("--partition", "-p", help="Slurm partition"),
    ] = CPU_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Convert search engine HDF results to Winnow-compatible format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    script = create_convert_search_results_script(search_hdf, output_path)
    job_name = "winnow_prep_search"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="02:00:00",
        memory="32G",
        cpus=4,
    )
    console.print(f"[green]Submitted {job_name}: {job_id}[/green]")
    return job_id


@app.command()
def score_instanovo(  # noqa: PLR0913
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to InstaNovo predictions CSV"),
    ] = INSTANOVO_PREDICTIONS,
    spectra: Annotated[
        Path,
        typer.Option("--spectra", "-s", help="Path to spectrum Parquet file"),
    ] = PREPARED_DIR / "instanovo_spectra.parquet",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for Winnow results"),
    ] = WINNOW_OUTPUT_DIR / "instanovo",
    fdr_threshold: Annotated[
        float,
        typer.Option("--fdr", help="FDR threshold (default: 0.01 = 1%)"),
    ] = 0.01,
    partition: Annotated[
        str,
        typer.Option("--partition", help="Slurm partition"),
    ] = GPU_PARTITION,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="Job dependency"),
    ] = None,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Run Winnow FDR estimation on InstaNovo predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)

    script = create_winnow_predict_script(
        predictions_path=predictions,
        spectra_path=spectra,
        output_dir=output_dir,
        fdr_threshold=fdr_threshold,
        label="InstaNovo",
    )
    job_name = "winnow_instanovo"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="04:00:00",
        memory="32G",
        cpus=4,
        gpus=1,
        dependency=dependency,
    )
    console.print(f"[green]Submitted {job_name}: {job_id}[/green]")
    return job_id


@app.command()
def score_search_engine(  # noqa: PLR0913
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to converted search engine CSV"),
    ] = PREPARED_DIR / "search_engine_predictions.csv",
    spectra: Annotated[
        Path,
        typer.Option("--spectra", "-s", help="Path to spectrum Parquet file"),
    ] = PREPARED_DIR / "spectra.parquet",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for Winnow results"),
    ] = WINNOW_OUTPUT_DIR / "search_engine",
    fdr_threshold: Annotated[
        float,
        typer.Option("--fdr", help="FDR threshold (default: 0.01 = 1%)"),
    ] = 0.01,
    partition: Annotated[
        str,
        typer.Option("--partition", help="Slurm partition"),
    ] = GPU_PARTITION,
    dependency: Annotated[
        str | None,
        typer.Option("--dependency", "-d", help="Job dependency"),
    ] = None,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job script without submitting"),
    ] = False,
) -> str | None:
    """Run Winnow FDR estimation on search engine results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    script = create_winnow_predict_script(
        predictions_path=predictions,
        spectra_path=spectra,
        output_dir=output_dir,
        fdr_threshold=fdr_threshold,
        label="Search Engine",
    )
    job_name = "winnow_search"

    if dry_run:
        console.print(f"\n[bold]Job: {job_name}[/bold]")
        console.print(script)
        return None

    job_id = submit_job(
        script,
        job_name,
        LOGS_DIR,
        partition=partition,
        time="04:00:00",
        memory="32G",
        cpus=4,
        gpus=1,
        dependency=dependency,
    )
    console.print(f"[green]Submitted {job_name}: {job_id}[/green]")
    return job_id


@app.command()
def score_all(  # noqa: PLR0915
    fdr_threshold: Annotated[
        float,
        typer.Option("--fdr", help="FDR threshold (default: 0.01 = 1%)"),
    ] = 0.01,
    cpu_partition: Annotated[
        str,
        typer.Option("--cpu-partition", help="Slurm partition for CPU jobs"),
    ] = CPU_PARTITION,
    gpu_partition: Annotated[
        str,
        typer.Option("--gpu-partition", help="Slurm partition for GPU jobs"),
    ] = GPU_PARTITION,
    dry_run: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--dry-run", help="Print job scripts without submitting"),
    ] = False,
) -> None:
    """Run full Winnow scoring pipeline for both InstaNovo and search engine.

    Pipeline steps:
    1. Prepare spectra (HDF → Parquet)
    2. Prepare search engine results (HDF → CSV)
    3. Score InstaNovo predictions
    4. Score search engine predictions
    """
    console.print("[bold cyan]Winnow Scoring Pipeline[/bold cyan]")
    console.print(f"  Spectra HDF dir: {SPECTRA_HDF_DIR}")
    console.print(f"  Search results: {SEARCH_SPECLIB_DIR}")
    console.print(f"  InstaNovo predictions: {INSTANOVO_PREDICTIONS}")
    console.print(f"  FDR threshold: {fdr_threshold}")
    console.print()

    # Step 1: Prepare spectra
    console.print("\n[bold]Step 1: Prepare spectra (HDF → Parquet)[/bold]")
    spectra_parquet = PREPARED_DIR / "spectra.parquet"
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)

    spectra_script = create_prepare_spectra_script(SPECTRA_HDF_DIR, spectra_parquet)
    spectra_job_name = "winnow_prep_spectra"

    spectra_job_id = None
    if dry_run:
        console.print(f"  [dim]Would submit: {spectra_job_name}[/dim]")
    else:
        spectra_job_id = submit_job(
            spectra_script,
            spectra_job_name,
            LOGS_DIR,
            partition=cpu_partition,
            time="04:00:00",
            memory="64G",
            cpus=4,
        )
        console.print(f"  [green]Submitted {spectra_job_name}: {spectra_job_id}[/green]")

    # Step 2: Prepare search engine results
    console.print("\n[bold]Step 2: Prepare search engine results (HDF → CSV)[/bold]")
    search_csv = PREPARED_DIR / "search_engine_predictions.csv"
    search_hdf = SEARCH_SPECLIB_DIR / "7_uniprotkb_Monodelphis_domestica_psm_tsv_5_batch_0.hdf"

    search_script = create_convert_search_results_script(search_hdf, search_csv)
    search_job_name = "winnow_prep_search"

    search_job_id = None
    if dry_run:
        console.print(f"  [dim]Would submit: {search_job_name}[/dim]")
    else:
        search_job_id = submit_job(
            search_script,
            search_job_name,
            LOGS_DIR,
            partition=cpu_partition,
            time="02:00:00",
            memory="32G",
            cpus=4,
        )
        console.print(f"  [green]Submitted {search_job_name}: {search_job_id}[/green]")

    # Determine dependencies for scoring jobs
    prep_dependency = None
    if spectra_job_id and search_job_id:
        prep_dependency = f"afterok:{spectra_job_id}:{search_job_id}"
    elif spectra_job_id:
        prep_dependency = f"afterok:{spectra_job_id}"

    # Step 3: Score InstaNovo predictions
    console.print("\n[bold]Step 3: Score InstaNovo predictions[/bold]")
    instanovo_output = WINNOW_OUTPUT_DIR / "instanovo"
    WINNOW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if prep_dependency:
        console.print(f"  Dependency: afterok:{spectra_job_id}")

    instanovo_script = create_winnow_predict_script(
        predictions_path=INSTANOVO_PREDICTIONS,
        spectra_path=spectra_parquet,
        output_dir=instanovo_output,
        fdr_threshold=fdr_threshold,
        label="InstaNovo",
    )
    instanovo_job_name = "winnow_instanovo"

    if dry_run:
        console.print(f"  [dim]Would submit: {instanovo_job_name}[/dim]")
    else:
        instanovo_dep = f"afterok:{spectra_job_id}" if spectra_job_id else None
        instanovo_job_id = submit_job(
            instanovo_script,
            instanovo_job_name,
            LOGS_DIR,
            partition=gpu_partition,
            time="04:00:00",
            memory="32G",
            cpus=4,
            gpus=1,
            dependency=instanovo_dep,
        )
        console.print(f"  [green]Submitted {instanovo_job_name}: {instanovo_job_id}[/green]")

    # Step 4: Score search engine predictions
    console.print("\n[bold]Step 4: Score search engine predictions[/bold]")
    search_output = WINNOW_OUTPUT_DIR / "search_engine"

    if prep_dependency:
        console.print(f"  Dependency: {prep_dependency}")

    search_score_script = create_winnow_predict_script(
        predictions_path=search_csv,
        spectra_path=spectra_parquet,
        output_dir=search_output,
        fdr_threshold=fdr_threshold,
        label="Search Engine",
    )
    search_score_job_name = "winnow_search"

    if dry_run:
        console.print(f"  [dim]Would submit: {search_score_job_name}[/dim]")
    else:
        search_score_job_id = submit_job(
            search_score_script,
            search_score_job_name,
            LOGS_DIR,
            partition=gpu_partition,
            time="04:00:00",
            memory="32G",
            cpus=4,
            gpus=1,
            dependency=prep_dependency,
        )
        console.print(f"  [green]Submitted {search_score_job_name}: {search_score_job_id}[/green]")

    console.print("\n[bold green]Winnow scoring pipeline submitted![/bold green]")
    console.print("\nResults will be saved to:")
    console.print(f"  InstaNovo: {instanovo_output}")
    console.print(f"  Search engine: {search_output}")


@app.command()
def status() -> None:
    """Check status of submitted jobs."""
    import getpass

    result = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "squeue",
            "-u",
            getpass.getuser(),
            "--format=%.10i %.30j %.10P %.8T %.10M %.10l %.6D %R",
        ],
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
