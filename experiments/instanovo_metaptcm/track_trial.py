"""Track scalar trial metrics with the owner's verified W&B account."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import typer
import wandb

app = typer.Typer()


def flatten_scalars(data: dict, prefix: str) -> dict[str, float | int]:
    pending = [(prefix, data)]
    output = {}
    for _ in range(10000):
        if not pending:
            return output
        name, value = pending.pop()
        if isinstance(value, dict):
            pending.extend((f"{name}/{key}", item) for key, item in value.items())
        elif (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        ):
            output[name] = value
    raise ValueError("Trial metrics exceed the bounded scalar traversal")


def send_progress(run, path: Path, offset: int) -> int:
    if not path.exists():
        return offset
    with path.open() as stream:
        stream.seek(offset)
        for _ in range(10000):
            line_start = stream.tell()
            line = stream.readline()
            if not line:
                return stream.tell()
            if not line.endswith("\n"):
                return line_start
            run.log(flatten_scalars(json.loads(line), "train"))
    raise ValueError("Trial progress exceeds the bounded record count")


def watch_trial(run, command: list[str], output: Path, limit_seconds: int) -> int:
    child_environment = dict(os.environ)
    child_environment["WANDB_MODE"] = "disabled"
    offset = 0
    deadline = time.monotonic() + limit_seconds
    with subprocess.Popen(command, env=child_environment) as process:
        while process.poll() is None and time.monotonic() < deadline:
            offset = send_progress(run, output / "progress.jsonl", offset)
            time.sleep(2)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            raise TimeoutError("Bounded trial process exceeded its wall limit")
        send_progress(run, output / "progress.jsonl", offset)
        assert process.returncode is not None
        return process.returncode


def start_tracking(
    entity: str,
    project: str,
    expected_username: str,
    output_dir: Path,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
):
    api = wandb.Api(overrides={"base_url": "https://api.wandb.ai"}, timeout=20)
    actual_username = api.viewer.username
    if actual_username != expected_username:
        raise PermissionError("W&B credentials belong to a different user")
    assert entity == expected_username, "use the verified owner's personal workspace"
    assert batch_size > 0 and measure_steps > 0
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = wandb.Settings(
        base_url="https://api.wandb.ai",
        console="off",
        disable_git=True,
        disable_code=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
        disable_job_creation=True,
        save_code=False,
    )
    config = {
        "model": "InstaNovo 1.2.2",
        "initialization": "from_scratch",
        "dataset": "MetaPTCM v0.8.3_holdout10",
        "variant": "train_peptdeep_bootstrap_5",
        "full_training_rows": 59544300,
        "batch_size": batch_size,
        "warmup_updates": warmup_steps,
        "measured_updates": measure_steps,
        "tracking_username": actual_username,
        "peak_processing": "native_torch_200_peaks_50_2500_mz_1pct_precursor_2Da",
        "artifacts_uploaded": False,
    }
    run = wandb.init(
        entity=entity,
        project=project,
        mode="online",
        dir=str(output_dir),
        name=f"metaptcm-{output_dir.parent.name}-b{batch_size}",
        group=output_dir.parent.name,
        job_type="compute-trial",
        config=config,
        tags=["instanovo", "metaptcm", "from-scratch", "compute-budget"],
        settings=settings,
    )
    (output_dir / "wandb_run.json").write_text(
        json.dumps(
            {
                "id": run.id,
                "url": run.url,
                "entity": entity,
                "project": project,
                "authenticated_username": actual_username,
            },
            indent=2,
        )
    )
    return run


def child_command(
    train_path: str,
    valid_path: str,
    residues_path: Path,
    preflight_receipt: Path,
    output_dir: Path,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    max_seconds: int,
) -> list[str]:
    script_dir = Path(__file__).resolve().parent
    assert max_seconds > 100
    assert (script_dir / "local_only.py").is_file()
    return [
        sys.executable,
        str(script_dir / "local_only.py"),
        str(script_dir / "train_trial.py"),
        "--train-path",
        train_path,
        "--valid-path",
        valid_path,
        "--residues-path",
        str(residues_path),
        "--preflight-receipt",
        str(preflight_receipt),
        "--output-dir",
        str(output_dir),
        "--batch-size",
        str(batch_size),
        "--warmup-steps",
        str(warmup_steps),
        "--measure-steps",
        str(measure_steps),
        "--max-train-seconds",
        str(max_seconds - 100),
    ]


@app.command()
def main(
    train_path: Annotated[str, typer.Option()],
    valid_path: Annotated[str, typer.Option()],
    residues_path: Annotated[Path, typer.Option(exists=True)],
    preflight_receipt: Annotated[Path, typer.Option(exists=True)],
    output_dir: Annotated[Path, typer.Option()],
    batch_size: Annotated[int, typer.Option(min=1)],
    warmup_steps: Annotated[int, typer.Option(min=0)],
    measure_steps: Annotated[int, typer.Option(min=2)],
    entity: str = "pjhartout",
    project: str = "instanovo-metaptcm",
    expected_username: str = "pjhartout",
    max_seconds: int = 700,
) -> None:
    command = child_command(
        train_path,
        valid_path,
        residues_path,
        preflight_receipt,
        output_dir,
        batch_size,
        warmup_steps,
        measure_steps,
        max_seconds,
    )
    run = start_tracking(
        entity,
        project,
        expected_username,
        output_dir,
        batch_size,
        warmup_steps,
        measure_steps,
    )
    result = 1
    try:
        result = watch_trial(run, command, output_dir, max_seconds)
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            metrics = flatten_scalars(summary, "trial")
            run.log(metrics)
            run.summary.update(metrics)
        run.summary["trial/exit_code"] = result
    finally:
        run.finish(exit_code=result)
    if result:
        raise typer.Exit(result)


if __name__ == "__main__":
    app()
