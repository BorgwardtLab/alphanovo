#!/usr/bin/env python3
"""Submit all compute jobs for the multi-dataset benchmark pipeline.

Orchestrates the full pipeline with SLURM dependencies:

1. RAW → mzML      (CPU)  — all datasets
2. mzML → HDF      (CPU)  — datasets without HDF files
3. AlphaNovo       (GPU)  — datasets without predictions
4. InstaNovo       (GPU)  — datasets without predictions

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # Dry run (print what would be submitted):
    uv run python experiments/new_benchmark/submit_all_compute.py submit --dry-run

    # Submit everything:
    uv run python experiments/new_benchmark/submit_all_compute.py submit
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

# Import dataset_paths from calibration common
_CALIBRATION_DIR = Path(__file__).resolve().parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import WORKTREE, dataset_paths, discover_datasets  # noqa: E402

console = Console()
app = typer.Typer(help="Submit all benchmark compute jobs.")

# Partition configuration
GPU_PARTITION = "p.hpcl8"
CPU_PARTITION = "p.hpcl8"

# Shared paths
CHECKPOINT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt")
INSTANOVO_DIR = Path("/fs/pool/pool-hartout/Documents/Git/Instanovo")


def _submit_job(
    job_script: str,
    job_name: str,
    log_dir: Path,
    partition: str,
    time: str,
    memory: str,
    cpus: int,
    gpus: int = 0,
    dependency: str | None = None,
    dry_run: bool = False,
) -> str | None:
    """Submit a SLURM job and return the job ID (or None for dry runs)."""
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

    if dry_run:
        console.print(f"  [dim]Would submit: {job_name} (partition={partition})[/dim]")
        return None

    result = subprocess.run(  # noqa: S603
        cmd,
        input=job_script,
        capture_output=True,
        text=True,
        check=True,
    )
    job_id = result.stdout.strip().split()[-1]
    console.print(f"  [green]Submitted {job_name}: {job_id}[/green]")
    return job_id


# ---------------------------------------------------------------------------
# Job script generators
# ---------------------------------------------------------------------------


def _raw_to_mzml_script(raw_file: Path, output_dir: Path) -> str:
    """Create bash script for RAW → mzML conversion."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail
        echo "Converting {raw_file.name} to mzML"
        echo "Start: $(date) | Node: $(hostname)"

        OUTPUT_DIR="{output_dir}"
        INPUT_FILE="{raw_file}"
        mkdir -p "$OUTPUT_DIR"

        if command -v ThermoRawFileParser &> /dev/null; then
            ThermoRawFileParser -i "$INPUT_FILE" -o "$OUTPUT_DIR" -f 2
        elif command -v mono &> /dev/null && [ -f "/fs/home/wallmann/bin/ThermoRawFileParser.exe" ]; then
            mono /fs/home/wallmann/bin/ThermoRawFileParser.exe -i "$INPUT_FILE" -o "$OUTPUT_DIR" -f 2
        elif command -v apptainer &> /dev/null; then
            INPUT_DIR=$(dirname "$INPUT_FILE")
            FILENAME=$(basename "$INPUT_FILE")
            apptainer exec \\
                --bind "$INPUT_DIR:/input:ro" \\
                --bind "$OUTPUT_DIR:/output" \\
                docker://chambm/pwiz-skyline-i-agree-to-the-vendor-licenses:latest \\
                wine msconvert \\
                --mzML \\
                --filter "peakPicking vendor msLevel=1-2" \\
                --filter "zeroSamples removeExtra" \\
                -o /output \\
                "/input/$FILENAME"
        else
            echo "ERROR: No RAW file converter found!"
            exit 1
        fi

        EXPECTED="{output_dir / raw_file.stem}.mzML"
        [ -f "$EXPECTED" ] && echo "SUCCESS: $EXPECTED" || {{ echo "FAIL: $EXPECTED not found"; exit 1; }}
        echo "End: $(date)"
    """)


def _mzml_to_hdf_script(dataset: str, mzml_dir: Path, hdf_dir: Path) -> str:
    """Create bash script for mzML → HDF conversion."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail
        echo "Converting mzML → HDF for {dataset}"
        echo "Start: $(date) | Node: $(hostname)"

        cd {WORKTREE}
        mkdir -p "{hdf_dir}"

        uv run python -m alphanovo.utils.converters.mzml_to_speclib \\
            "{mzml_dir}/*.mzML" \\
            --output "{hdf_dir}"

        echo "HDF files created:"
        ls -lh "{hdf_dir}"/*.hdf 2>/dev/null || echo "No HDF files found!"
        echo "End: $(date)"
    """)


def _alphanovo_script(hdf_file: Path, output_dir: Path) -> str:
    """Create bash script for AlphaNovo inference on a single HDF file."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail
        echo "AlphaNovo inference: {hdf_file.name}"
        echo "Start: $(date) | Node: $(hostname)"

        cd {WORKTREE}
        mkdir -p "{output_dir}"

        uv run python scripts/inference.py \\
            inference.model.checkpoint="{CHECKPOINT_PATH}" \\
            inference.peak_path="{hdf_file}" \\
            inference.output_path="{output_dir}" \\
            inference.save_speclib=false \\
            inference.save_winnow=true \\
            model.dim_model=512 \\
            model.n_beams=5 \\
            model.num_return_sequences=5 \\
            model.prediction_method=constrained \\
            logs.wandb.enable=false \\
            logs.tb.enable=false \\
            logs.comet.enable=false \\
            logs.csv.enable=false

        echo "End: $(date)"
    """)


def _instanovo_script(mzml_dir: Path, output_path: Path) -> str:
    """Create bash script for InstaNovo inference."""
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail
        echo "InstaNovo inference"
        echo "Start: $(date) | Node: $(hostname)"
        nvidia-smi

        cd {INSTANOVO_DIR}

        if ! uv run python -c "import instanovo" 2>/dev/null; then
            echo "Installing InstaNovo..."
            uv sync
        fi

        echo "Input mzML files:"
        ls -la {mzml_dir}/*.mzML 2>/dev/null || echo "No mzML files found yet"

        uv run instanovo predict \\
            --data-path "{mzml_dir}/*.mzML" \\
            --output-path "{output_path}" \\
            --denovo \\
            --with-refinement

        echo "Output: {output_path}"
        [ -f "{output_path}" ] && wc -l "{output_path}" || echo "Output not found!"
        echo "End: $(date)"
    """)


# ---------------------------------------------------------------------------
# Main command
# ---------------------------------------------------------------------------


@app.command()
def submit(
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print what would be submitted without submitting"),
    ] = False,
    gpu_partition: Annotated[
        str,
        typer.Option("--gpu-partition", help="SLURM partition for GPU jobs"),
    ] = GPU_PARTITION,
    cpu_partition: Annotated[
        str,
        typer.Option("--cpu-partition", help="SLURM partition for CPU jobs"),
    ] = CPU_PARTITION,
) -> None:
    """Submit all compute jobs for all datasets with proper dependencies."""
    datasets = discover_datasets()
    console.print(f"[bold cyan]Submitting pipeline for {len(datasets)} datasets: {datasets}[/bold cyan]\n")

    all_jobs: list[tuple[str, str | None, str]] = []  # (dataset, job_id, description)

    for dataset in datasets:
        paths = dataset_paths(dataset)
        mzml_dir = paths.root / "mzml"

        console.print(f"\n[bold]{'=' * 60}[/bold]")
        console.print(f"[bold cyan]{dataset}[/bold cyan]")
        console.print(f"[bold]{'=' * 60}[/bold]")

        # -------------------------------------------------------------
        # Step 1: RAW → mzML (CPU)
        # -------------------------------------------------------------
        console.print("\n[bold]Step 1: RAW → mzML[/bold]")
        raw_files = sorted(paths.raw_data.glob("*.raw"))
        mzml_job_ids: list[str] = []

        if not raw_files:
            console.print(f"  [yellow]No RAW files found in {paths.raw_data}[/yellow]")
        else:
            mzml_dir.mkdir(parents=True, exist_ok=True)
            for raw_file in raw_files:
                expected = mzml_dir / f"{raw_file.stem}.mzML"
                if expected.exists():
                    console.print(f"  [dim]Skip {raw_file.name} (mzML exists)[/dim]")
                    continue

                script = _raw_to_mzml_script(raw_file, mzml_dir)
                job_name = f"mzml_{dataset[:8]}_{raw_file.stem[:12]}"
                job_id = _submit_job(
                    script,
                    job_name,
                    paths.logs,
                    partition=cpu_partition,
                    time="02:00:00",
                    memory="16G",
                    cpus=2,
                    dry_run=dry_run,
                )
                if job_id:
                    mzml_job_ids.append(job_id)
                all_jobs.append((dataset, job_id, f"RAW→mzML: {raw_file.name}"))

            if not mzml_job_ids and not dry_run:
                console.print("  [dim]All mzML files already exist[/dim]")

        mzml_dep = f"afterok:{':'.join(mzml_job_ids)}" if mzml_job_ids else None

        # -------------------------------------------------------------
        # Step 2: mzML → HDF (CPU, depends on step 1)
        # -------------------------------------------------------------
        console.print("\n[bold]Step 2: mzML → HDF[/bold]")
        existing_hdf = list(paths.hdf.glob("*.hdf")) if paths.hdf.exists() else []

        hdf_job_id: str | None = None
        if len(existing_hdf) >= len(raw_files) and existing_hdf:
            console.print(f"  [dim]Already have {len(existing_hdf)} HDF files — skipping[/dim]")
        else:
            script = _mzml_to_hdf_script(dataset, mzml_dir, paths.hdf)
            job_name = f"hdf_{dataset[:15]}"
            hdf_job_id = _submit_job(
                script,
                job_name,
                paths.logs,
                partition=cpu_partition,
                time="04:00:00",
                memory="32G",
                cpus=4,
                dependency=mzml_dep,
                dry_run=dry_run,
            )
            all_jobs.append((dataset, hdf_job_id, "mzML→HDF"))

        # Dependency for AlphaNovo: HDF job if submitted, else mzML job
        alphanovo_dep = None
        if hdf_job_id:
            alphanovo_dep = f"afterok:{hdf_job_id}"

        # -------------------------------------------------------------
        # Step 3: AlphaNovo inference (GPU, depends on step 2)
        # -------------------------------------------------------------
        console.print("\n[bold]Step 3: AlphaNovo inference[/bold]")
        existing_preds = list(paths.predictions.glob("*_winnow.csv")) if paths.predictions.exists() else []

        if len(existing_preds) >= len(raw_files) * 2 and existing_preds:
            console.print(f"  [dim]Already have {len(existing_preds)} prediction files — skipping[/dim]")
        elif not existing_hdf:
            # No HDF yet — submit based on expected files derived from RAW
            if hdf_job_id:
                console.print("  [yellow]HDF files pending — AlphaNovo will run after HDF conversion[/yellow]")
            else:
                console.print("  [yellow]No HDF files and no HDF job — skipping AlphaNovo[/yellow]")
            paths.predictions.mkdir(parents=True, exist_ok=True)
            for raw_file in raw_files:
                hdf_file = paths.hdf / f"{raw_file.stem}.hdf"
                output_csv = paths.predictions / f"{raw_file.stem}_winnow.csv"
                if output_csv.exists():
                    continue

                script = _alphanovo_script(hdf_file, paths.predictions)
                job_name = f"an_{dataset[:5]}_{raw_file.stem[:12]}"
                job_id = _submit_job(
                    script,
                    job_name,
                    paths.logs,
                    partition=gpu_partition,
                    time="02:00:00",
                    memory="32G",
                    cpus=4,
                    gpus=1,
                    dependency=alphanovo_dep,
                    dry_run=dry_run,
                )
                all_jobs.append((dataset, job_id, f"AlphaNovo: {raw_file.stem}"))
        else:
            # HDF files exist — submit for any missing predictions
            paths.predictions.mkdir(parents=True, exist_ok=True)
            hdf_files = sorted(paths.hdf.glob("*.hdf"))
            submitted = 0
            for hdf_file in hdf_files:
                output_csv = paths.predictions / f"{hdf_file.stem}_winnow.csv"
                if output_csv.exists():
                    continue

                script = _alphanovo_script(hdf_file, paths.predictions)
                job_name = f"an_{dataset[:5]}_{hdf_file.stem[:12]}"
                job_id = _submit_job(
                    script,
                    job_name,
                    paths.logs,
                    partition=gpu_partition,
                    time="02:00:00",
                    memory="32G",
                    cpus=4,
                    gpus=1,
                    dependency=alphanovo_dep,
                    dry_run=dry_run,
                )
                all_jobs.append((dataset, job_id, f"AlphaNovo: {hdf_file.stem}"))
                submitted += 1

            if submitted == 0 and not dry_run:
                console.print("  [dim]All AlphaNovo predictions exist[/dim]")

        # -------------------------------------------------------------
        # Step 4: InstaNovo inference (GPU, depends on step 1)
        # -------------------------------------------------------------
        console.print("\n[bold]Step 4: InstaNovo inference[/bold]")
        instanovo_output = paths.predictions_instanovo / "instanovo_predictions.csv"

        if instanovo_output.exists():
            console.print(f"  [dim]Already exists: {instanovo_output}[/dim]")
        else:
            paths.predictions_instanovo.mkdir(parents=True, exist_ok=True)
            script = _instanovo_script(mzml_dir, instanovo_output)
            job_name = f"inovo_{dataset[:12]}"
            job_id = _submit_job(
                script,
                job_name,
                paths.logs,
                partition=gpu_partition,
                time="12:00:00",
                memory="64G",
                cpus=8,
                gpus=1,
                dependency=mzml_dep,
                dry_run=dry_run,
            )
            all_jobs.append((dataset, job_id, "InstaNovo"))

        # -------------------------------------------------------------
        # Step 5: Preprocess InstaNovo (CPU, depends on step 4)
        # -------------------------------------------------------------
        console.print("\n[bold]Step 5: Preprocess InstaNovo[/bold]")
        preprocessed_path = paths.predictions_instanovo / "preprocessed_predictions.csv"

        instanovo_dep = None
        # Find the InstaNovo job ID if it was just submitted
        inovo_jobs = [jid for ds_name, jid, desc in all_jobs if ds_name == dataset and "InstaNovo" in desc and jid]
        if inovo_jobs:
            instanovo_dep = f"afterok:{':'.join(inovo_jobs)}"

        if preprocessed_path.exists() and instanovo_output.exists():
            console.print(f"  [dim]Already preprocessed: {preprocessed_path}[/dim]")
        elif not instanovo_output.exists() and not inovo_jobs:
            console.print("  [dim]No InstaNovo predictions and no pending job — skipping[/dim]")
        else:
            preprocess_script = dedent(f"""\
                #!/bin/bash
                set -euo pipefail
                echo "Preprocessing InstaNovo predictions for {dataset}"
                echo "Start: $(date) | Node: $(hostname)"

                cd {WORKTREE}
                uv run python experiments/new_benchmark/02_model_inference/preprocess_instanovo.py \
                    --dataset {dataset}

                echo "End: $(date)"
            """)
            job_name = f"preproc_{dataset[:12]}"
            job_id = _submit_job(
                preprocess_script,
                job_name,
                paths.logs,
                partition=cpu_partition,
                time="01:00:00",
                memory="16G",
                cpus=2,
                dependency=instanovo_dep,
                dry_run=dry_run,
            )
            all_jobs.append((dataset, job_id, "Preprocess InstaNovo"))

    # Summary
    console.print(f"\n\n[bold cyan]{'=' * 60}[/bold cyan]")
    console.print("[bold cyan]Submission Summary[/bold cyan]")
    console.print(f"[bold cyan]{'=' * 60}[/bold cyan]\n")

    table = Table(show_header=True)
    table.add_column("Dataset")
    table.add_column("Job ID")
    table.add_column("Description")

    for ds, jid, desc in all_jobs:
        table.add_row(ds, jid or "(dry-run)", desc)

    console.print(table)
    console.print(f"\nTotal jobs: {len(all_jobs)}")


if __name__ == "__main__":
    app()
