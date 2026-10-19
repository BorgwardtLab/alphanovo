"""Run the GPU suite with separate parallel and distributed pytest processes."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)
ROOT = Path(__file__).resolve().parents[1]
SLURM_LAUNCH_VARIABLES = (
    "SLURM_NTASKS",
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_NODEID",
    "SLURM_JOB_ID",
    "SLURM_STEP_ID",
)


def run_tests(max_processes: int) -> int:
    """Run both pytest lanes and return a failing exit status if either fails.

    Parameters
    ----------
    max_processes : int
        Upper bound on parallel pytest workers, also capped by allocated CPUs.

    Returns
    -------
    int
        The last failing lane's exit status, or zero when both lanes pass.
    """
    assert max_processes > 0
    checkpoint = ROOT / "tests/test_data/tiny_alphanovo.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Required committed test fixture is missing: {checkpoint}")
    environment = dict(os.environ)
    workers = min(max_processes, int(environment.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    assert workers > 0
    environment.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONHASHSEED="42",
        DDP_TIMEOUT_SECONDS="30",
        PYTHONUNBUFFERED="1",
    )
    # Lightning must spawn its own test workers rather than detect Submitit's rank.
    for key in SLURM_LAUNCH_VARIABLES:
        environment.pop(key, None)
    lanes = (
        ["-n", str(workers), "--dist", "loadfile", "./tests/", "./alphanovo/"],
        ["-n", "0", "-m", "ddp", "./tests/"],
    )
    status = 0
    for arguments in lanes:
        logger.info("Running pytest {}", " ".join(arguments))
        result = subprocess.run(  # noqa: S603 - literal argv, no shell
            [sys.executable, "-m", "pytest", "--durations=25", *arguments],
            cwd=ROOT,
            env=environment,
            check=False,
        )
        if result.returncode:
            status = result.returncode
    return status


@app.command()
def main(
    max_processes: Annotated[int, typer.Option(min=1, help="Maximum parallel pytest workers.")] = 8,
) -> None:
    """Run GPU and distributed tests inside an existing allocation."""
    configure_logging(ROOT / "logs/tests/runner.log")
    raise typer.Exit(run_tests(max_processes))


if __name__ == "__main__":
    app()
