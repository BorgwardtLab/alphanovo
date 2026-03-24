#!/usr/bin/env python3
"""Submit SLURM jobs for PeptDeepPTCM scoring pipeline.

Supports both AlphaNovo and InstaNovo predictions via a ``--model`` flag.

Dependency chain::

    [Convert_top1 x N] (CPU) --> [Predict_top1 x N] (GPU) --┐
                                                              ├--> [Score x N] (CPU) --> [Merge] (CPU)
    [Convert_beam2 x N] (CPU) --> [Predict_beam2 x N] (GPU) ┘

Supports both TTO (pre-computed context) and no-TTO (zero context) conditions
for AlphaNovo.

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark
    uv run python experiments/calibration/03_calibration/winnow_ptcm/submit_scoring.py \
        submit --model alphanovo
    uv run python experiments/calibration/03_calibration/winnow_ptcm/submit_scoring.py \
        submit --model instanovo --dry-run
    uv run python experiments/calibration/03_calibration/winnow_ptcm/submit_scoring.py \
        status --model alphanovo
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Annotated, Optional

import typer
from rich.console import Console

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import (
    CONTEXT_PATH,
    PARTITION_CPU,
    PARTITION_GPU,
    PTCM_MODEL_DIR,
    PTCM_VENV,
    SCRIPT_DIR,
    WORKTREE,
    dataset_paths,
    get_num_hdf_files,
    submit_job,
)

console = Console()
app = typer.Typer()

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _get_output_dirs(
    model: str,
    no_tto: bool,
    root: Path,
) -> tuple[Path, Path, Path, Path]:
    """Return (ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir).

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    no_tto : bool
        Whether to use the no-TTO (zero context) condition.
    root : Path
        Dataset root directory.

    Returns
    -------
    tuple[Path, Path, Path, Path]
        Input, predicted, scored, and log directories.
    """
    suffix = "_no_tto" if no_tto else ""
    if model == "alphanovo":
        ptcm_input_dir = root / f"ptcm_input{suffix}"
        ptcm_predicted_dir = root / f"ptcm_predicted{suffix}"
        ptcm_scored_dir = root / f"ptcm_scored_alphanovo{suffix}"
    else:
        ptcm_input_dir = root / f"ptcm_input_instanovo{suffix}"
        ptcm_predicted_dir = root / f"ptcm_predicted_instanovo{suffix}"
        ptcm_scored_dir = root / f"ptcm_scored_instanovo{suffix}"
    log_dir = root / "logs"
    return ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir


def _get_context_path(model: str, no_tto: bool, root: Path) -> Path:
    """Return the context JSON path.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    no_tto : bool
        Whether to use the zero-context path.
    root : Path
        Dataset root directory.

    Returns
    -------
    Path
        Path to the context JSON file.
    """
    if no_tto:
        suffix = "_instanovo" if model == "instanovo" else ""
        return root / f"ptcm_input{suffix}_no_tto" / "zero_context.json"
    return CONTEXT_PATH


# ---------------------------------------------------------------------------
# SLURM script generators
# ---------------------------------------------------------------------------

_WINNOW_PTCM_DIR = SCRIPT_DIR / "03_calibration" / "winnow_ptcm"


def _create_convert_script(
    model: str,
    file_idx: int,
    ptcm_input_dir: Path,
    log_dir: Path,
    no_tto: bool,
    dataset: str,
    predictions_dir: Path,
    predictions_csv: Path,
    hdf_dir: Path,
    beam: str = "top1",
) -> str:
    """Create SLURM job script for the conversion step.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    file_idx : int
        File index to convert.
    ptcm_input_dir : Path
        Output directory for alphabase HDFs.
    log_dir : Path
        SLURM log directory.
    no_tto : bool
        Whether this is a no-TTO run.
    dataset : str
        Dataset name.
    predictions_dir : Path
        Predictions directory (AlphaNovo).
    predictions_csv : Path
        Predictions CSV path (InstaNovo).
    hdf_dir : Path
        HDF files directory.
    beam : str
        Beam identifier: ``"top1"`` or ``"beam2"``.

    Returns
    -------
    str
        SLURM job script content.
    """
    beam_tag = "b2_" if beam == "beam2" else ""
    tag = f"{'in_' if model == 'instanovo' else ''}{'notto_' if no_tto else ''}{beam_tag}"
    model_flag = f"--model {model}"
    beam_flag = f" \\\n            --beam {beam}" if beam != "top1" else ""

    if model == "alphanovo":
        src_flag = f"--predictions-dir {predictions_dir}"
    else:
        src_flag = f"--predictions-csv {predictions_csv}"

    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_conv_{tag}{file_idx}
        #SBATCH --output={log_dir}/ptcm_conv_{tag}{file_idx}_%j.out
        #SBATCH --error={log_dir}/ptcm_conv_{tag}{file_idx}_%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=16G

        set -euo pipefail
        echo "Converting {model} file {file_idx} ({beam}) to alphabase HDF"
        echo "Time: $(date)"
        echo "Node: $(hostname)"

        cd {SCRIPT_DIR}

        uv run --extra calibration python {_WINNOW_PTCM_DIR}/convert_to_ptcm.py convert \\
            {model_flag} \\
            --dataset {dataset} \\
            {src_flag} \\
            --hdf-dir {hdf_dir} \\
            --output-dir {ptcm_input_dir} \\
            --context-path {CONTEXT_PATH} \\
            --file-idx {file_idx}{beam_flag}

        echo "Convert {file_idx} ({beam}) complete"
        echo "End time: $(date)"
    """)


def _create_zero_context_script(ptcm_input_dir: Path, log_dir: Path) -> str:
    """Create SLURM script to generate the zero-context JSON file.

    Parameters
    ----------
    ptcm_input_dir : Path
        Directory where the zero context file will be written.
    log_dir : Path
        SLURM log directory.

    Returns
    -------
    str
        SLURM job script content.
    """
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_zeroctx
        #SBATCH --output={log_dir}/ptcm_zeroctx_%j.out
        #SBATCH --error={log_dir}/ptcm_zeroctx_%j.err
        #SBATCH --time=00:10:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=1
        #SBATCH --mem=4G

        set -euo pipefail
        echo "Creating zero context file"
        cd {SCRIPT_DIR}

        uv run --extra calibration python {_WINNOW_PTCM_DIR}/convert_to_ptcm.py create-zero-ctx \\
            --context-path {CONTEXT_PATH} \\
            --output {ptcm_input_dir}/zero_context.json

        echo "Zero context created"
    """)


def _create_predict_script(
    model: str,
    file_idx: int,
    ptcm_input_dir: Path,
    ptcm_predicted_dir: Path,
    context_path: Path,
    log_dir: Path,
    no_tto: bool,
    beam: str = "top1",
) -> str:
    """Create SLURM job script for PeptDeepPTCM prediction.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    file_idx : int
        File index to predict.
    ptcm_input_dir : Path
        Directory with alphabase HDF input files.
    ptcm_predicted_dir : Path
        Output directory for predicted speclibs.
    context_path : Path
        Path to context JSON.
    log_dir : Path
        SLURM log directory.
    no_tto : bool
        Whether this is a no-TTO run.
    beam : str
        Beam identifier: ``"top1"`` or ``"beam2"``.

    Returns
    -------
    str
        SLURM job script content.
    """
    beam_tag = "b2_" if beam == "beam2" else ""
    beam_suffix = "_beam2" if beam == "beam2" else ""
    tag = f"{'in_' if model == 'instanovo' else ''}{'notto_' if no_tto else ''}{beam_tag}"
    beam_flag = f" \\\n            --beam {beam}" if beam != "top1" else ""
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_pred_{tag}{file_idx}
        #SBATCH --output={log_dir}/ptcm_pred_{tag}{file_idx}_%j.out
        #SBATCH --error={log_dir}/ptcm_pred_{tag}{file_idx}_%j.err
        #SBATCH --time=08:00:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --gres=gpu:rtx5000:1
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        set -euo pipefail
        echo "PeptDeepPTCM prediction for {model} file {file_idx} ({beam})"
        echo "Time: $(date)"
        echo "Node: $(hostname)"
        echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"

        # Activate PTCM venv
        source {PTCM_VENV}/bin/activate

        cd {SCRIPT_DIR}

        python {_WINNOW_PTCM_DIR}/score_ptcm.py predict \\
            --input-hdf {ptcm_input_dir}/ptcm_input_{file_idx}{beam_suffix}.hdf \\
            --output-dir {ptcm_predicted_dir} \\
            --context-path {context_path} \\
            --model-dir {PTCM_MODEL_DIR} \\
            --file-idx {file_idx}{beam_flag}

        echo "Prediction {file_idx} ({beam}) complete"
        echo "End time: $(date)"
    """)


def _create_score_script(
    model: str,
    file_idx: int,
    ptcm_predicted_dir: Path,
    ptcm_input_dir: Path,
    ptcm_scored_dir: Path,
    log_dir: Path,
    no_tto: bool,
    predictions_dir: Path,
    hdf_dir: Path,
) -> str:
    """Create SLURM job script for spectral scoring.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    file_idx : int
        File index to score.
    ptcm_predicted_dir : Path
        Directory with predicted speclib HDFs.
    ptcm_input_dir : Path
        PTCM input directory (for valid masks and per-file CSVs).
    ptcm_scored_dir : Path
        Output directory for scored CSVs.
    log_dir : Path
        SLURM log directory.
    no_tto : bool
        Whether this is a no-TTO run.
    predictions_dir : Path
        Original predictions directory.
    hdf_dir : Path
        HDF files directory.

    Returns
    -------
    str
        SLURM job script content.
    """
    tag = f"{'in_' if model == 'instanovo' else ''}{'notto_' if no_tto else ''}"

    # For InstaNovo, per-file CSVs are saved in ptcm_input_dir by convert step.
    score_predictions_dir = predictions_dir if model == "alphanovo" else ptcm_input_dir

    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_score_{tag}{file_idx}
        #SBATCH --output={log_dir}/ptcm_score_{tag}{file_idx}_%j.out
        #SBATCH --error={log_dir}/ptcm_score_{tag}{file_idx}_%j.err
        #SBATCH --time=02:00:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        set -euo pipefail
        echo "Scoring {model} file {file_idx} with PeptDeepPTCM predictions"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run --extra calibration python {_WINNOW_PTCM_DIR}/score_ptcm.py score \\
            --predicted-dir {ptcm_predicted_dir} \\
            --predictions-dir {score_predictions_dir} \\
            --hdf-dir {hdf_dir} \\
            --input-dir {ptcm_input_dir} \\
            --output-dir {ptcm_scored_dir} \\
            --file-idx {file_idx} \\
            --include-chimeric

        echo "Score {file_idx} complete"
        echo "End time: $(date)"
    """)


def _create_merge_script(
    model: str,
    ptcm_scored_dir: Path,
    log_dir: Path,
    no_tto: bool,
) -> str:
    """Create the merge job script.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    ptcm_scored_dir : Path
        Directory with scored per-file CSVs.
    log_dir : Path
        SLURM log directory.
    no_tto : bool
        Whether this is a no-TTO run.

    Returns
    -------
    str
        SLURM job script content.
    """
    tag = f"{'in_' if model == 'instanovo' else ''}{'notto_' if no_tto else ''}"
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_merge_{tag}
        #SBATCH --output={log_dir}/ptcm_merge_{tag}%j.out
        #SBATCH --error={log_dir}/ptcm_merge_{tag}%j.err
        #SBATCH --time=00:30:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=32G

        set -euo pipefail
        echo "Merging PeptDeepPTCM scored files for {model}"
        echo "Time: $(date)"

        cd {SCRIPT_DIR}

        uv run --extra calibration python {_WINNOW_PTCM_DIR}/score_ptcm.py merge \\
            --output-dir {ptcm_scored_dir}

        echo "Merge complete"
        echo "End time: $(date)"
    """)


_IRT_SCRIPT_DIR = SCRIPT_DIR / "03_calibration" / "winnow_prosit"


def _create_irt_script(
    model: str,
    ptcm_scored_dir: Path,
    hdf_dir: Path,
    log_dir: Path,
    no_tto: bool,
) -> str:
    """Create SLURM job script for iRT error computation (PTCM backend).

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    ptcm_scored_dir : Path
        Directory containing ``all_scored.csv`` (with ``predicted_rt`` column).
    hdf_dir : Path
        Experimental HDF files directory.
    log_dir : Path
        SLURM log directory.
    no_tto : bool
        Whether this is a no-TTO run.

    Returns
    -------
    str
        SLURM job script content.
    """
    tag = f"{'in_' if model == 'instanovo' else ''}{'notto_' if no_tto else ''}"
    return dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name=ptcm_irt_{tag}
        #SBATCH --output={log_dir}/ptcm_irt_{tag}%j.out
        #SBATCH --error={log_dir}/ptcm_irt_{tag}%j.err
        #SBATCH --time=01:00:00
        #SBATCH --partition={PARTITION_CPU}
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=16G

        set -euo pipefail
        echo "Computing iRT error for {model} (PTCM backend)"
        echo "Time: $(date)"

        cd {WORKTREE}

        uv run --extra calibration python {_IRT_SCRIPT_DIR}/score_irt.py \\
            --predictor ptcm \\
            --denovo-model {model} \\
            --scored-csv {ptcm_scored_dir}/all_scored.csv \\
            --hdf-dir {hdf_dir}

        echo "iRT scoring complete"
        echo "End time: $(date)"
    """)


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@app.command()
def submit(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    no_tto: bool = typer.Option(False, "--no-tto", help="Use zero context (no TTO)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print scripts without submitting"),
    dependency: Annotated[
        Optional[str],
        typer.Option("--dependency", "-d", help="SLURM job dependency (afterok:JOBID)"),
    ] = None,
    suffix: Annotated[
        str,
        typer.Option("--suffix", help="Suffix for directory names (e.g. _noconstraint)"),
    ] = "",
) -> None:
    """Submit the PeptDeepPTCM scoring pipeline.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    dataset : str
        Dataset name.
    no_tto : bool
        Submit with zero context (no test-time optimisation).
    dry_run : bool
        Print the first job scripts without actually submitting.
    dependency : str | None
        Optional SLURM job dependency string.
    suffix : str
        Suffix for directory names (e.g. ``"_noconstraint"``).
    """
    if model not in ("alphanovo", "instanovo"):
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    paths = dataset_paths(dataset)
    if suffix and model == "alphanovo":
        predictions_dir = paths.root / f"predictions{suffix}"
    else:
        predictions_dir = paths.predictions
    predictions_csv = paths.predictions_instanovo / "preprocessed_predictions.csv"

    num_files = get_num_hdf_files(paths.hdf)
    ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir = _get_output_dirs(model, no_tto, paths.root)
    # Apply suffix to output directories
    if suffix:
        ptcm_input_dir = Path(str(ptcm_input_dir) + suffix)
        ptcm_predicted_dir = Path(str(ptcm_predicted_dir) + suffix)
        ptcm_scored_dir = Path(str(ptcm_scored_dir) + suffix)
    context_path = _get_context_path(model, no_tto, paths.root)
    condition = "no-TTO (zero context)" if no_tto else "TTO (pre-computed context)"

    console.print(f"\n[bold cyan]PeptDeepPTCM Scoring Pipeline -- {model}[/bold cyan]")
    console.print(f"  Dataset: {dataset}")
    console.print(f"  Condition: {condition}")
    console.print(f"  HDF files: {num_files}")
    console.print(f"  Context: {context_path}")
    console.print(f"  Model dir: {PTCM_MODEL_DIR}")
    console.print(f"  PTCM venv: {PTCM_VENV}")
    console.print(f"  Input dir: {ptcm_input_dir}")
    console.print(f"  Predicted dir: {ptcm_predicted_dir}")
    console.print(f"  Scored dir: {ptcm_scored_dir}")
    if model == "alphanovo":
        console.print(f"  Predictions dir: {predictions_dir}")
    else:
        console.print(f"  Predictions CSV: {predictions_csv}")
    if dependency:
        console.print(f"  Dependency: {dependency}")
    console.print()

    if not PTCM_VENV.exists():
        console.print(f"[red]PTCM venv not found at {PTCM_VENV}[/red]")
        console.print("[yellow]Create it with: cd peptdeepptcm && python -m venv .venv && pip install -e .[/yellow]")
        raise typer.Exit(1)

    if model == "instanovo" and not predictions_csv.exists():
        if dependency is None:
            console.print(f"[red]Predictions CSV not found: {predictions_csv}[/red]")
            raise typer.Exit(1)
        console.print(f"[yellow]Predictions CSV not yet available (dependency pending): {predictions_csv}[/yellow]")

    # Ensure directories exist
    for d in [ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if dry_run:
        console.print("[dim]Dry run -- showing first job scripts[/dim]\n")
        console.print("[bold]Convert top-1 job 0:[/bold]")
        console.print(
            _create_convert_script(
                model,
                0,
                ptcm_input_dir,
                log_dir,
                no_tto,
                dataset=dataset,
                predictions_dir=predictions_dir,
                predictions_csv=predictions_csv,
                hdf_dir=paths.hdf,
                beam="top1",
            )
        )
        console.print("[bold]Convert beam-2 job 0:[/bold]")
        console.print(
            _create_convert_script(
                model,
                0,
                ptcm_input_dir,
                log_dir,
                no_tto,
                dataset=dataset,
                predictions_dir=predictions_dir,
                predictions_csv=predictions_csv,
                hdf_dir=paths.hdf,
                beam="beam2",
            )
        )
        if no_tto:
            console.print("[bold]Zero context job:[/bold]")
            console.print(_create_zero_context_script(ptcm_input_dir, log_dir))
        console.print("[bold]Predict top-1 job 0:[/bold]")
        console.print(
            _create_predict_script(
                model,
                0,
                ptcm_input_dir,
                ptcm_predicted_dir,
                context_path,
                log_dir,
                no_tto,
                beam="top1",
            )
        )
        console.print("[bold]Predict beam-2 job 0:[/bold]")
        console.print(
            _create_predict_script(
                model,
                0,
                ptcm_input_dir,
                ptcm_predicted_dir,
                context_path,
                log_dir,
                no_tto,
                beam="beam2",
            )
        )
        console.print("[bold]Score job 0 (with chimeric):[/bold]")
        console.print(
            _create_score_script(
                model,
                0,
                ptcm_predicted_dir,
                ptcm_input_dir,
                ptcm_scored_dir,
                log_dir,
                no_tto,
                predictions_dir=predictions_dir,
                hdf_dir=paths.hdf,
            )
        )
        console.print("[bold]Merge job:[/bold]")
        console.print(_create_merge_script(model, ptcm_scored_dir, log_dir, no_tto))
        console.print("[bold]iRT job (PTCM backend):[/bold]")
        console.print(_create_irt_script(model, ptcm_scored_dir, paths.hdf, log_dir, no_tto))
        return

    # Phase 1a: Convert top-1 jobs (CPU, parallel)
    console.print("[bold]Phase 1a: Converting top-1 predictions to alphabase HDF[/bold]")
    convert_top1_job_ids: list[str] = []
    for i in range(num_files):
        script = _create_convert_script(
            model,
            i,
            ptcm_input_dir,
            log_dir,
            no_tto,
            dataset=dataset,
            predictions_dir=predictions_dir,
            predictions_csv=predictions_csv,
            hdf_dir=paths.hdf,
            beam="top1",
        )
        job_id = submit_job(script, f"Convert top1 {i}", after=dependency)
        if job_id:
            convert_top1_job_ids.append(job_id)

    # Phase 1b: Convert beam-2 jobs (CPU, parallel, same deps as top-1)
    console.print(f"\n[bold]Phase 1b: Converting beam-2 predictions to alphabase HDF[/bold]")
    convert_beam2_job_ids: list[str] = []
    for i in range(num_files):
        script = _create_convert_script(
            model,
            i,
            ptcm_input_dir,
            log_dir,
            no_tto,
            dataset=dataset,
            predictions_dir=predictions_dir,
            predictions_csv=predictions_csv,
            hdf_dir=paths.hdf,
            beam="beam2",
        )
        job_id = submit_job(script, f"Convert beam2 {i}", after=dependency)
        if job_id:
            convert_beam2_job_ids.append(job_id)

    # Phase 1c: Zero context (if no-TTO)
    zero_ctx_job_id = None
    if no_tto:
        script = _create_zero_context_script(ptcm_input_dir, log_dir)
        zero_ctx_job_id = submit_job(script, "Zero context", after=dependency)

    # Phase 2a: Predict top-1 jobs (GPU, parallel, depends on convert top-1)
    console.print(f"\n[bold]Phase 2a: PeptDeepPTCM top-1 prediction ({num_files} GPU jobs)[/bold]")
    predict_top1_job_ids: list[str] = []
    for i in range(num_files):
        deps = [convert_top1_job_ids[i]] if i < len(convert_top1_job_ids) else []
        if zero_ctx_job_id:
            deps.append(zero_ctx_job_id)

        script = _create_predict_script(
            model,
            i,
            ptcm_input_dir,
            ptcm_predicted_dir,
            context_path,
            log_dir,
            no_tto,
            beam="top1",
        )
        job_id = submit_job(script, f"Predict top1 {i}", after=deps or None)
        if job_id:
            predict_top1_job_ids.append(job_id)

    # Phase 2b: Predict beam-2 jobs (GPU, parallel, depends on convert beam-2)
    console.print(f"\n[bold]Phase 2b: PeptDeepPTCM beam-2 prediction ({num_files} GPU jobs)[/bold]")
    predict_beam2_job_ids: list[str] = []
    for i in range(num_files):
        deps = [convert_beam2_job_ids[i]] if i < len(convert_beam2_job_ids) else []
        if zero_ctx_job_id:
            deps.append(zero_ctx_job_id)

        script = _create_predict_script(
            model,
            i,
            ptcm_input_dir,
            ptcm_predicted_dir,
            context_path,
            log_dir,
            no_tto,
            beam="beam2",
        )
        job_id = submit_job(script, f"Predict beam2 {i}", after=deps or None)
        if job_id:
            predict_beam2_job_ids.append(job_id)

    # Phase 3: Score jobs (CPU, depends on BOTH top-1 and beam-2 predict)
    console.print(f"\n[bold]Phase 3: Spectral scoring with chimeric ({num_files} CPU jobs)[/bold]")
    score_job_ids: list[str] = []
    for i in range(num_files):
        deps: list[str] = []
        if i < len(predict_top1_job_ids):
            deps.append(predict_top1_job_ids[i])
        if i < len(predict_beam2_job_ids):
            deps.append(predict_beam2_job_ids[i])
        script = _create_score_script(
            model,
            i,
            ptcm_predicted_dir,
            ptcm_input_dir,
            ptcm_scored_dir,
            log_dir,
            no_tto,
            predictions_dir=predictions_dir,
            hdf_dir=paths.hdf,
        )
        job_id = submit_job(script, f"Score {i}", after=deps or None)
        if job_id:
            score_job_ids.append(job_id)

    # Phase 4: Merge job (depends on all score jobs)
    console.print(f"\n[bold]Phase 4: Merge[/bold]")
    merge_id = None
    if score_job_ids:
        script = _create_merge_script(model, ptcm_scored_dir, log_dir, no_tto)
        merge_id = submit_job(script, "Merge", after=score_job_ids)

    # Phase 5: iRT scoring (depends on merge)
    console.print(f"\n[bold]Phase 5: iRT scoring (PTCM backend)[/bold]")
    irt_id = None
    if merge_id:
        script = _create_irt_script(model, ptcm_scored_dir, paths.hdf, log_dir, no_tto)
        irt_id = submit_job(script, "iRT (PTCM)", after=merge_id)

    # Write last job ID for downstream dependency chaining (P3.24)
    last_id = irt_id or merge_id
    if last_id:
        (ptcm_scored_dir / ".last_job_id").write_text(last_id)

    total_jobs = (
        len(convert_top1_job_ids)
        + len(convert_beam2_job_ids)
        + len(predict_top1_job_ids)
        + len(predict_beam2_job_ids)
        + len(score_job_ids)
        + (1 if merge_id else 0)
        + (1 if irt_id else 0)
    )
    console.print(f"\n[green]Submitted {total_jobs} jobs[/green]")
    console.print(f"Output will be in: {ptcm_scored_dir}")


@app.command()
def status(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model name: alphanovo or instanovo"),
    ],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    no_tto: bool = typer.Option(False, "--no-tto", help="Check no-TTO condition"),
) -> None:
    """Check status of PeptDeepPTCM scoring jobs.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    dataset : str
        Dataset name.
    no_tto : bool
        Check the no-TTO condition directories.
    """
    import getpass

    if model not in ("alphanovo", "instanovo"):
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)

    paths = dataset_paths(dataset)
    ptcm_input_dir, ptcm_predicted_dir, ptcm_scored_dir, _ = _get_output_dirs(model, no_tto, paths.root)
    condition = "no-TTO" if no_tto else "TTO"

    console.print(f"\n[bold cyan]PeptDeepPTCM Status -- {model} ({condition})[/bold cyan]\n")

    num_files = get_num_hdf_files(paths.hdf)

    convert_top1 = [f for f in ptcm_input_dir.glob("ptcm_input_*.hdf") if "beam2" not in f.name]
    convert_beam2 = list(ptcm_input_dir.glob("ptcm_input_*_beam2.hdf"))
    console.print(f"[bold]Convert top-1:[/bold] {len(convert_top1)} / {num_files}")
    console.print(f"[bold]Convert beam-2:[/bold] {len(convert_beam2)} / {num_files}")

    predict_top1 = [f for f in ptcm_predicted_dir.glob("predicted_*.hdf") if "beam2" not in f.name]
    predict_beam2 = list(ptcm_predicted_dir.glob("predicted_*_beam2.hdf"))
    console.print(f"[bold]Predict top-1:[/bold] {len(predict_top1)} / {num_files}")
    console.print(f"[bold]Predict beam-2:[/bold] {len(predict_beam2)} / {num_files}")

    score_files = list(ptcm_scored_dir.glob("scored_file_*.csv"))
    console.print(f"[bold]Score:[/bold] {len(score_files)} / {num_files}")

    merged = ptcm_scored_dir / "all_scored.csv"
    console.print(f"[bold]Merged:[/bold] {'Yes' if merged.exists() else 'No'}")

    # Show running SLURM jobs
    tag = "in_" if model == "instanovo" else ""
    notto_tag = "notto_" if no_tto else ""
    prefix = (
        f"ptcm_conv_{tag}{notto_tag},ptcm_conv_{tag}{notto_tag}b2_,"
        f"ptcm_pred_{tag}{notto_tag},ptcm_pred_{tag}{notto_tag}b2_,"
        f"ptcm_score_{tag}{notto_tag},ptcm_merge_{tag}{notto_tag}"
    )

    console.print(f"\n[bold]Running SLURM Jobs:[/bold]")
    result = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-n", prefix],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout.strip():
        console.print(result.stdout)
    else:
        console.print(f"  No PeptDeepPTCM {model} jobs running")


if __name__ == "__main__":
    app()
