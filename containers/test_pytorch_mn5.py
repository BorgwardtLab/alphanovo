"""Check the host and Singularity PyTorch runtimes in an MN5 GPU allocation."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import torch
import typer
from loguru import logger
from torch.optim import Muon

import alphanovo
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)
PROJECT = Path(__file__).resolve().parents[1]
MN5_PROJECT = Path("/gpfs/projects/ehpc608")


@app.command()
def main(
    *,
    container_check: Annotated[bool, typer.Option(hidden=True)] = False,
    container: Annotated[Path, typer.Option(envvar="MN5_CONTAINER")] = MN5_PROJECT / "containers/python-3.12.sif",
    venv: Annotated[Path | None, typer.Option(envvar="MN5_VENV")] = None,
) -> None:
    """Check CUDA operations and required imports before testing the container."""
    job_id = os.environ["SLURM_JOB_ID"]
    runtime = "container" if container_check else "host"
    configure_logging(PROJECT / f"logs/mn5/pytorch_{job_id}_{runtime}.log")
    assert torch.cuda.is_available(), "MN5 runtime cannot access an allocated CUDA GPU"
    assert torch.distributed.is_nccl_available(), "MN5 runtime lacks NCCL support"
    assert torch.backends.cudnn.is_available(), "MN5 runtime lacks cuDNN support"
    assert Muon is torch.optim.Muon
    tensor = torch.randn(100, 100, device="cuda")
    product = tensor @ tensor.T
    torch.cuda.synchronize()
    assert product.shape == tensor.shape
    logger.info(
        "{}: torch={}, CUDA={}, GPU={}, alphanovo={}",
        runtime,
        torch.__version__,
        torch.version.cuda,
        torch.cuda.get_device_name(0),
        alphanovo.__version__,
    )
    if container_check:
        return
    selected_venv = venv if venv is not None else MN5_PROJECT / os.environ["USER"] / "alphanovo_venv"
    interpreter = selected_venv / "bin/python"
    for required in (container, selected_venv):
        if not required.exists():
            raise FileNotFoundError(f"Required MN5 runtime is missing: {required}")
    environment = dict(os.environ)
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    command = [
        "singularity",
        "exec",
        "--nv",
        "--bind",
        "/gpfs:/gpfs",
        "--bind",
        "/apps:/apps",
        "--bind",
        "/usr/local/cuda-12.6:/usr/local/cuda-12.6",
        "--pwd",
        str(PROJECT),
        str(container),
        str(interpreter),
        str(Path(__file__).resolve()),
        "--container-check",
    ]
    with TemporaryDirectory(prefix="mn5_", dir="/tmp") as temporary:
        environment.update(SINGULARITY_TMPDIR=temporary, SINGULARITYENV_LD_LIBRARY_PATH=environment["LD_LIBRARY_PATH"])
        subprocess.run(command, cwd=PROJECT, env=environment, check=True)  # noqa: S603 - literal argv, no shell
    logger.info("Both MN5 PyTorch runtimes passed using submitter interpreter {}", sys.executable)


if __name__ == "__main__":
    app()
