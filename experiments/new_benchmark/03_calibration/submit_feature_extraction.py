#!/usr/bin/env python3
"""Submit SLURM array jobs for distributed feature extraction.

Orchestrates the full pipeline:
  Phase 0: Build shard→project index
  Phase 1: Tier 1 feature extraction (per-project array)
  Phase 2: Tier 2 XIC feature extraction (per-project array)

Usage
-----
::

    uv run python experiments/new_benchmark/03_calibration/submit_feature_extraction.py \
        submit --phases 0 1 2

    # Just Tier 1:
    uv run python experiments/new_benchmark/03_calibration/submit_feature_extraction.py \
        submit --phases 1

    # Just Tier 2 (assumes shard index exists):
    uv run python experiments/new_benchmark/03_calibration/submit_feature_extraction.py \
        submit --phases 2
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

_CALIBRATION_DIR = Path(__file__).resolve().parent
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))
from common import DATA_ROOT, WORKTREE, submit_job

app = typer.Typer()

PARTITION = "p.hpcl94c"
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark" / "03_calibration"
OUTPUT_DIR = WORKTREE / "experiments" / "new_benchmark" / "05_analysis" / "results"
SHARD_INDEX = SCRIPT_DIR / "shard_index.json"
CACHE_DIR = DATA_ROOT / "conversion_cache"
LOGS_DIR = WORKTREE / "experiments" / "new_benchmark" / "03_calibration" / "logs"


def _get_projects() -> list[str]:
    """Get project list from the shard index."""
    if not SHARD_INDEX.exists():
        raise FileNotFoundError(f"Shard index not found: {SHARD_INDEX}. Run phase 0 first.")
    with open(SHARD_INDEX) as f:
        return sorted(json.load(f).keys())


def _submit_phase0() -> str | None:
    """Submit shard index build job."""
    script = f"""\
#!/bin/bash
#SBATCH --job-name=shard_index
#SBATCH --partition={PARTITION}
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output={LOGS_DIR}/shard_index_%j.out

cd {WORKTREE}
source .venv/bin/activate
python {SCRIPT_DIR}/build_shard_index.py --output {SHARD_INDEX}
"""
    return submit_job(script, "Phase 0: Shard index")


def _submit_phase1(projects: list[str], after: str | None = None) -> str | None:
    """Submit Tier 1 feature extraction array job."""
    n_projects = len(projects)
    projects_json = json.dumps(projects)

    script = f"""\
#!/bin/bash
#SBATCH --job-name=tier1_features
#SBATCH --partition={PARTITION}
#SBATCH --array=0-{n_projects - 1}
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output={LOGS_DIR}/tier1_%a_%j.out

cd {WORKTREE}
source .venv/bin/activate

PROJECTS='{projects_json}'
PROJECT=$(python -c "import json; print(json.loads('$PROJECTS')[$SLURM_ARRAY_TASK_ID])")

echo "Processing project: $PROJECT (task $SLURM_ARRAY_TASK_ID)"

python {SCRIPT_DIR}/extract_features.py extract \\
    --project "$PROJECT" \\
    --shard-index {SHARD_INDEX} \\
    --output-dir {OUTPUT_DIR}
"""
    return submit_job(script, f"Phase 1: Tier 1 features ({n_projects} projects)", after=after)


def _submit_phase2(projects: list[str], after: str | None = None) -> str | None:
    """Submit Tier 2 XIC feature extraction array job."""
    n_projects = len(projects)
    projects_json = json.dumps(projects)

    script = f"""\
#!/bin/bash
#SBATCH --job-name=tier2_xic
#SBATCH --partition={PARTITION}
#SBATCH --array=0-{n_projects - 1}
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output={LOGS_DIR}/tier2_%a_%j.out

cd {WORKTREE}
source .venv/bin/activate

PROJECTS='{projects_json}'
PROJECT=$(python -c "import json; print(json.loads('$PROJECTS')[$SLURM_ARRAY_TASK_ID])")

echo "Processing project: $PROJECT (task $SLURM_ARRAY_TASK_ID)"

python {SCRIPT_DIR}/extract_xic_features.py \\
    --project "$PROJECT" \\
    --shard-index {SHARD_INDEX} \\
    --output-dir {OUTPUT_DIR} \\
    --cache-dir {CACHE_DIR}
"""
    return submit_job(script, f"Phase 2: Tier 2 XIC features ({n_projects} projects)", after=after)


@app.command()
def submit(
    phases: Annotated[
        list[int],
        typer.Option("--phases", help="Phases to run (0, 1, 2)"),
    ] = [0, 1, 2],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print scripts without submitting"),
    ] = False,
) -> None:
    """Submit feature extraction SLURM jobs."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if dry_run:
        logger.info("Dry run — not submitting jobs")

    phase0_id: str | None = None
    phase1_id: str | None = None

    if 0 in phases:
        logger.info("Submitting Phase 0: Shard index build")
        if not dry_run:
            phase0_id = _submit_phase0()
        else:
            logger.info("  [dry run] Would submit shard index job")

    if 1 in phases or 2 in phases:
        if phase0_id is not None:
            logger.info("Phases 1/2 will wait for shard index (dependency)")
        elif not SHARD_INDEX.exists():
            logger.error(f"Shard index not found at {SHARD_INDEX}. Include phase 0 or run it first.")
            raise typer.Exit(1)

    projects = _get_projects() if SHARD_INDEX.exists() else []

    if 1 in phases:
        if not projects and phase0_id is not None:
            logger.info("Phase 1 will be submitted after Phase 0 completes (projects TBD)")
        elif projects:
            logger.info(f"Submitting Phase 1: Tier 1 features for {len(projects)} projects")
            if not dry_run:
                phase1_id = _submit_phase1(projects, after=phase0_id)
            else:
                logger.info(f"  [dry run] Would submit array job for {len(projects)} projects")

    if 2 in phases:
        after = phase1_id or phase0_id
        if projects:
            logger.info(f"Submitting Phase 2: Tier 2 XIC features for {len(projects)} projects")
            if not dry_run:
                _submit_phase2(projects, after=after)
            else:
                logger.info(f"  [dry run] Would submit array job for {len(projects)} projects")


@app.command()
def list_projects() -> None:
    """List projects from the shard index."""
    projects = _get_projects()
    for p in projects:
        print(p)
    print(f"\nTotal: {len(projects)} projects")


if __name__ == "__main__":
    app()
