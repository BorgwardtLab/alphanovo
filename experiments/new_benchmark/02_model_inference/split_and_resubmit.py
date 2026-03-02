#!/usr/bin/env python3
"""Split large HDF files and resubmit timed-out inference jobs.

Splits each missing HDF file into N chunks, submits inference for each chunk,
then provides a merge command to concatenate winnow CSVs.

Usage:
    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # Resubmit missing monodelphis files (2 chunks each)
    uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py \
        --dataset monodelphis --chunks 2

    # Resubmit neurospora_crassa with 15 chunks (very large files)
    uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py \
        --dataset neurospora_crassa --chunks 15

    # Dry run
    uv run python experiments/new_benchmark/02_model_inference/split_and_resubmit.py \
        --dataset chromera_velia --chunks 2 --dry-run
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import h5py
import numpy as np
import typer
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import WORKTREE, dataset_paths  # noqa: E402

console = Console()
app = typer.Typer()

CHECKPOINT_PATH = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/rope_best_1_3_26/model-epoch09-step036770-peprecall0.3287.ckpt"
)
GPU_PARTITION = "p.hpcl8"
TARGET_SPECTRA_PER_CHUNK = 12000


def split_hdf(src: Path, out_dir: Path, n_chunks: int) -> list[Path]:
    """Split an HDF file into n_chunks smaller files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = []

    with h5py.File(src, "r") as f:
        lib = f["library"]
        prec = lib["precursor_df"]
        n_spectra = len(prec["spec_idx"])
        frag = lib["fragment_df"]

        indices = np.arange(n_spectra)
        splits = np.array_split(indices, n_chunks)

        for i, split_idx in enumerate(splits):
            chunk_path = out_dir / f"{src.stem}_chunk{i}.hdf"
            if chunk_path.exists():
                console.print(f"  [dim]Chunk already exists: {chunk_path.name}[/dim]")
                chunks.append(chunk_path)
                continue

            start, end = int(split_idx[0]), int(split_idx[-1]) + 1
            frag_start = int(prec["flat_frag_start_idx"][start])
            frag_stop = int(prec["flat_frag_stop_idx"][end - 1])

            with h5py.File(chunk_path, "w") as out:
                out_lib = out.create_group("library")
                out_prec = out_lib.create_group("precursor_df")
                out_frag = out_lib.create_group("fragment_df")
                out_lib.create_group("fragment_intensity_df")
                out_lib.create_group("fragment_mz_df")
                out_lib.create_group("protein_df")

                for key in prec:
                    data = prec[key][start:end]
                    if key in ("flat_frag_start_idx", "flat_frag_stop_idx"):
                        data = data - frag_start
                    out_prec.create_dataset(key, data=data)

                for key in frag:
                    out_frag.create_dataset(key, data=frag[key][frag_start:frag_stop])

            console.print(f"  Created {chunk_path.name}: {len(split_idx)} spectra, {frag_stop - frag_start} fragments")
            chunks.append(chunk_path)

    return chunks


def create_inference_script(hdf_file: Path, output_dir: Path) -> str:
    return dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        echo "Running AlphaNovo inference: {hdf_file.name}"
        echo "Start time: $(date)"
        echo "Node: $(hostname)"

        cd {WORKTREE}

        uv run python scripts/inference.py \\
            inference.model.checkpoint="{CHECKPOINT_PATH}" \\
            inference.peak_path="{hdf_file}" \\
            inference.output_path="{output_dir}" \\
            inference.save_speclib=false \\
            inference.save_winnow=true \\
            data.dataset_type=in_memory \\
            model.dim_model=512 \\
            model.n_beams=5 \\
            model.num_return_sequences=5 \\
            model.prediction_method=constrained \\
            model.use_constraints=true \\
            logs.wandb.enable=false \\
            logs.tb.enable=false \\
            logs.comet.enable=false \\
            logs.csv.enable=false

        echo "Inference complete for {hdf_file.name}"
        echo "End time: $(date)"
    """)


def write_merge_script(
    merge_path: Path,
    predictions_dir: Path,
    chunk_map: dict[str, list[Path]],
) -> None:
    """Write a merge script that combines chunk winnow CSVs."""
    merge_code = dedent(f"""\
        #!/usr/bin/env python3
        \"\"\"Merge chunk winnow CSVs back into per-file winnow CSVs.\"\"\"
        import pandas as pd
        from pathlib import Path

        predictions_dir = Path("{predictions_dir}")
        chunk_dir = predictions_dir / "chunks"
        chunk_map = {repr({k: [str(p) for p in v] for k, v in chunk_map.items()})}

        for orig_stem, chunk_paths in chunk_map.items():
            winnow_out = predictions_dir / f"{{orig_stem}}_winnow.csv"
            if winnow_out.exists():
                print(f"Already exists: {{winnow_out.name}}")
                continue

            dfs = []
            all_found = True
            for cp in chunk_paths:
                chunk_stem = Path(cp).stem
                chunk_csv = chunk_dir / f"{{chunk_stem}}_winnow.csv"
                if not chunk_csv.exists():
                    print(f"Missing: {{chunk_csv.name}}")
                    all_found = False
                    break
                dfs.append(pd.read_csv(chunk_csv))

            if all_found and dfs:
                merged = pd.concat(dfs, ignore_index=True)
                merged.to_csv(winnow_out, index=False)
                print(f"Merged {{len(dfs)}} chunks -> {{winnow_out.name}} ({{len(merged)}} rows)")

        print("Done!")
    """)
    merge_path.write_text(merge_code)


@app.command()
def submit(
    dataset: Annotated[
        str,
        typer.Option("--dataset", "-d", help="Dataset name"),
    ] = "monodelphis",
    chunks: Annotated[
        int,
        typer.Option("--chunks", "-c", help="Number of chunks per file (0 = auto based on spectra count)"),
    ] = 0,
    time_limit: Annotated[
        str,
        typer.Option("--time", "-t", help="Time limit per chunk job"),
    ] = "02:00:00",
    nice: Annotated[
        int,
        typer.Option("--nice", help="SLURM nice value"),
    ] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print plan without submitting"),
    ] = False,
) -> None:
    """Split missing HDF files into chunks and resubmit inference."""
    paths = dataset_paths(dataset)
    hdf_dir = paths.hdf
    predictions_dir = paths.root / "predictions_rope"
    chunks_dir = paths.root / "hdf_chunks_rope"
    logs_dir = paths.logs

    hdf_files = sorted(hdf_dir.glob("*.hdf"))
    missing = []
    for f in hdf_files:
        winnow = predictions_dir / f"{f.stem}_winnow.csv"
        if not winnow.exists():
            missing.append(f)

    if not missing:
        console.print(f"[green]All {len(hdf_files)} files complete for {dataset}![/green]")
        return

    console.print(f"[bold cyan]Resubmitting {len(missing)}/{len(hdf_files)} missing files for {dataset}[/bold cyan]")
    console.print()

    all_job_ids = []
    chunk_map: dict[str, list[Path]] = {}

    for hdf_file in missing:
        with h5py.File(hdf_file, "r") as f:
            n_spectra = len(f["library"]["precursor_df"]["spec_idx"])

        if chunks > 0:
            n_chunks = chunks
        else:
            n_chunks = max(2, (n_spectra + TARGET_SPECTRA_PER_CHUNK - 1) // TARGET_SPECTRA_PER_CHUNK)

        console.print(f"[cyan]{hdf_file.name}[/cyan] ({n_spectra} spectra → {n_chunks} chunks)")
        chunk_files = split_hdf(hdf_file, chunks_dir, n_chunks)
        chunk_map[hdf_file.stem] = chunk_files

        for chunk in chunk_files:
            chunk_pred_dir = predictions_dir / "chunks"
            chunk_pred_dir.mkdir(parents=True, exist_ok=True)

            chunk_winnow = chunk_pred_dir / f"{chunk.stem}_winnow.csv"
            if chunk_winnow.exists():
                console.print(f"  [dim]Already done: {chunk.stem}[/dim]")
                continue

            if dry_run:
                console.print(f"  [dim]Would submit: {chunk.name}[/dim]")
                continue

            script = create_inference_script(chunk, chunk_pred_dir)
            job_name = f"an_{chunk.stem[:20]}"

            logs_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "sbatch",
                f"--job-name={job_name}",
                f"--partition={GPU_PARTITION}",
                f"--time={time_limit}",
                "--mem=32G",
                "--cpus-per-task=4",
                "--gres=gpu:1",
                f"--output={logs_dir / f'{job_name}_%j.out'}",
                f"--error={logs_dir / f'{job_name}_%j.err'}",
            ]
            if nice > 0:
                cmd.append(f"--nice={nice}")

            result = subprocess.run(  # noqa: S603
                cmd, input=script, capture_output=True, text=True, check=True
            )
            job_id = result.stdout.strip().split()[-1]
            all_job_ids.append(job_id)
            console.print(f"  [green]Submitted {job_id}: {chunk.name}[/green]")

    if dry_run:
        console.print(f"\n[bold yellow]Dry run: would submit chunk jobs[/bold yellow]")
    else:
        console.print(f"\n[bold green]Submitted {len(all_job_ids)} chunk jobs[/bold green]")

    merge_script = chunks_dir / "merge_chunks.py"
    write_merge_script(merge_script, predictions_dir, chunk_map)
    console.print(f"\n[dim]After chunks complete, merge with:[/dim]")
    console.print(f"[dim]  uv run python {merge_script}[/dim]")


@app.command()
def merge(
    dataset: Annotated[
        str,
        typer.Option("--dataset", "-d", help="Dataset name"),
    ] = "monodelphis",
) -> None:
    """Run the merge script for a dataset's chunks."""
    paths = dataset_paths(dataset)
    merge_script = paths.root / "hdf_chunks_rope" / "merge_chunks.py"
    if not merge_script.exists():
        console.print(f"[red]No merge script found at {merge_script}[/red]")
        raise typer.Exit(1)

    result = subprocess.run(  # noqa: S603
        ["uv", "run", "python", str(merge_script)],  # noqa: S607
        cwd=WORKTREE,
        capture_output=True,
        text=True,
        check=False,
    )
    console.print(result.stdout)
    if result.returncode != 0:
        console.print(f"[red]{result.stderr}[/red]")


if __name__ == "__main__":
    app()
