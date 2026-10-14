"""Bounded local-only recovery proof using the released native 95M model."""

import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
import typer
import yaml
from experiments.instanovo_metaptcm.checkpoint_store import CheckpointStore
from experiments.instanovo_metaptcm.freeze_source import verify_snapshot
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json, file_sha256
from experiments.instanovo_metaptcm.run_paths import validate_output_directory
from safetensors.torch import load_file

app = typer.Typer(pretty_exceptions_enable=False)
PACKAGE = Path(__file__).parent
MAX_NODES = 1000000
POLL_SECONDS = 0.05


@dataclass
class Harness:
    """Only children started by this harness are signalled or terminated."""

    output: Path
    config: Path
    train_path: str
    valid_path: str
    residues: Path
    preflight: Path
    batch_size: int
    deadline: float
    attempts: list

    def command(self, case: str, resume: bool, stop_after: int | None) -> list[str]:
        remaining = math.floor(self.deadline - time.monotonic() - 60)
        if remaining < 1:
            raise TimeoutError("Recovery proof has no child runtime left")
        command = [
            sys.executable,
            "-m",
            "experiments.instanovo_metaptcm.local_only",
            str(PACKAGE / "train_resumable.py"),
            "--config",
            str(self.config),
            "--train-path",
            self.train_path,
            "--valid-path",
            self.valid_path,
            "--residues-path",
            str(self.residues),
            "--preflight-receipt",
            str(self.preflight),
            "--output-dir",
            str(self.output / case),
            "--batch-size",
            str(self.batch_size),
            "--total-steps",
            "6",
            "--resume",
            "auto" if resume else "none",
            "--checkpoint-seconds",
            "0.1",
            "--max-seconds",
            str(remaining),
        ]
        if stop_after is not None:
            command.extend(["--stop-after-steps", str(stop_after)])
        if resume or case == "baseline":
            command.append("--verify-next-batch")
        return command


def local_environment() -> dict[str, str]:
    """Keep native training and its imported telemetry clients offline."""
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith(("AWS_", "S3_", "NEPTUNE_", "AICHOR_", "WANDB_")):
            environment.pop(name)
    environment.update(
        WANDB_MODE="disabled",
        NEPTUNE_MODE="offline",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return environment


def committed_step(output: Path) -> int | None:
    """A published receipt plus a durable progress line is enough to trigger a crash."""
    pointer = output / "checkpoints" / "latest.json"
    progress = output / "progress.jsonl"
    if not pointer.exists() or not progress.exists():
        return None
    reference = json.loads(pointer.read_text())
    generation = reference["generation"]
    if Path(generation).name != generation or not generation.startswith("checkpoint-"):
        raise ValueError("Published generation must be a direct checkpoint child")
    receipt_path = pointer.parent / generation / "complete.json"
    if file_sha256(receipt_path) != reference["receipt_sha256"]:
        raise ValueError("Published checkpoint receipt has a different hash")
    receipt = json.loads(receipt_path.read_text())
    records = progress.read_bytes().splitlines(keepends=True)
    if len(records) > 10000:
        raise ValueError("Verification progress exceeds its bounded length")
    durable = [json.loads(line)["global_step"] for line in records if line.endswith(b"\n")]
    step = receipt["completed_updates"]
    return step if type(step) is int and 1 <= step < 6 and max(durable, default=0) >= step else None


def kill_owned_group(process: Any) -> None:
    """Children are session leaders, so their worker processes share this owned group."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=20)


def await_attempt(harness: Harness, process: Any, case: str, trigger: str | None) -> dict:
    started = time.monotonic()
    action = None
    stop_deadline = harness.deadline - 60
    for _ in range(14000):
        result = process.poll()
        if result is not None:
            return {
                "case": case,
                "exit_code": result,
                "trigger": action,
                "wall_seconds": time.monotonic() - started,
            }
        if trigger and action is None:
            step = committed_step(harness.output / case)
            if step is not None:
                action = {"kind": trigger, "committed_step": step}
                if trigger == "kill":
                    kill_owned_group(process)
                    continue
                process.send_signal(signal.SIGUSR1)
        if time.monotonic() >= stop_deadline:
            process.send_signal(signal.SIGUSR1)
            try:
                process.wait(timeout=min(40, max(1, harness.deadline - time.monotonic() - 20)))
            except subprocess.TimeoutExpired:
                kill_owned_group(process)
            raise TimeoutError("Recovery proof reached its bounded child deadline")
        time.sleep(POLL_SECONDS)
    raise TimeoutError("Recovery proof exceeded its bounded polling count")


def attempt(
    harness: Harness,
    case: str,
    *,
    resume: bool = False,
    stop_after: int | None = None,
    trigger: str | None = None,
) -> dict:
    command = harness.command(case, resume, stop_after)
    number = sum(record["case"] == case for record in harness.attempts) + 1
    with (harness.output / f"{case}-attempt-{number}.log").open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=local_environment(),
            start_new_session=True,
        )
        try:
            record = await_attempt(harness, process, case, trigger)
        finally:
            if process.poll() is None:
                kill_owned_group(process)
    expected = -signal.SIGKILL if trigger == "kill" else 75 if trigger or stop_after else 0
    record.update(expected_exit_code=expected, resume=resume, stop_after_steps=stop_after)
    harness.attempts.append(record)
    atomic_write_json(harness.output / "attempts.json", {"attempts": harness.attempts})
    if record["exit_code"] != expected or (trigger and record["trigger"] is None):
        raise RuntimeError(f"{case} returned {record['exit_code']}; expected {expected}")
    return record


def tensor_difference(left: torch.Tensor, right: torch.Tensor) -> dict | None:
    if left.shape != right.shape or left.dtype != right.dtype:
        return {
            "kind": "tensor_metadata",
            "left_shape": list(left.shape),
            "right_shape": list(right.shape),
            "left_dtype": str(left.dtype),
            "right_dtype": str(right.dtype),
        }
    if torch.equal(left, right):
        return None
    if left.numel() == 0:
        return {"kind": "empty_tensor"}
    delta = (left.to(torch.float64) - right.to(torch.float64)).abs()
    scale = torch.maximum(left.to(torch.float64).abs(), right.to(torch.float64).abs())
    finite = bool(torch.isfinite(delta).all())
    return {
        "kind": "tensor_values",
        "max_absolute_difference": float(delta.max()) if finite else None,
        "max_relative_difference": float((delta / scale.clamp_min(1e-300)).max())
        if finite
        else None,
        "finite_difference": finite,
    }


def scalar_difference(left: Any, right: Any) -> dict | None:
    if type(left) is not type(right):
        return {"kind": "type", "left": type(left).__name__, "right": type(right).__name__}
    if left == right:
        return None
    if isinstance(left, (float, int)) and not isinstance(left, bool):
        difference = abs(left - right)
        return {
            "kind": "scalar_values",
            "absolute_difference": difference if math.isfinite(difference) else None,
        }
    return {"kind": "scalar_values"}


def compare_state(left: Any, right: Any) -> dict:
    """Record exact equality and measured differences without assuming CUDA tolerances."""
    pending = [("state", left, right)]
    differences, visited, mismatches = [], 0, 0
    for index in range(MAX_NODES):
        if not pending:
            return {
                "exact_equal": mismatches == 0,
                "visited_nodes": visited,
                "mismatched_nodes": mismatches,
                "differences": differences,
            }
        path, one, two = pending.pop()
        visited = index + 1
        difference = None
        if isinstance(one, dict) and isinstance(two, dict):
            if one.keys() != two.keys():
                difference = {"kind": "dictionary_keys"}
            else:
                pending.extend((f"{path}/{key}", one[key], two[key]) for key in one)
        elif isinstance(one, (list, tuple)) and isinstance(two, type(one)):
            if len(one) != len(two):
                difference = {"kind": "sequence_length", "left": len(one), "right": len(two)}
            else:
                pending.extend(
                    (f"{path}/{index}", a, b)
                    for index, (a, b) in enumerate(zip(one, two, strict=True))
                )
        elif isinstance(one, torch.Tensor) and isinstance(two, torch.Tensor):
            difference = tensor_difference(one, two)
        elif isinstance(one, np.ndarray) and isinstance(two, np.ndarray):
            difference = tensor_difference(torch.from_numpy(one), torch.from_numpy(two))
        else:
            difference = scalar_difference(one, two)
        if difference:
            mismatches += 1
            if len(differences) < 100:
                differences.append({"path": path, **difference})
        if len(pending) > MAX_NODES:
            raise ValueError("Native state comparison exceeds its bounded traversal")
    raise ValueError("Native state comparison exceeds its bounded traversal")


def native_checkpoint(output: Path) -> tuple[Path, dict]:
    provenance = json.loads((output / "provenance.json").read_text())
    store = CheckpointStore(output / "checkpoints", provenance)
    generation = store.load("auto")
    if generation is None or store.completed_updates != 6:
        raise ValueError("Final native checkpoint must contain six successful optimizer updates")
    receipt = json.loads((generation / "complete.json").read_text())
    return generation, receipt


def load_native(path: Path) -> Any:
    if path.suffix == ".safetensors":
        return load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=False)


def compare_case(harness: Harness, case: str, baseline: Path, baseline_receipt: dict) -> dict:
    generation, receipt = native_checkpoint(harness.output / case)
    if receipt["provenance"] != baseline_receipt["provenance"]:
        raise ValueError("Verification cases differ in native training provenance")
    names = receipt["files"].keys()
    if names != baseline_receipt["files"].keys():
        raise ValueError("Verification cases have different native state files")
    required = {
        "model.safetensors",
        "optimizer.bin",
        "scheduler.bin",
        "random_states_0.pkl",
        "custom_checkpoint_0.pkl",
        "custom_checkpoint_1.pkl",
        "scaler.pt",
    }
    if not required.issubset(names):
        raise ValueError("The native FP16 recovery proof is missing required checkpoint state")
    files = {}
    for name in sorted(names):
        if time.monotonic() >= harness.deadline:
            raise TimeoutError("Native comparisons reached the recovery proof deadline")
        files[name] = compare_state(load_native(baseline / name), load_native(generation / name))
    one = json.loads((harness.output / "baseline" / "training_summary.json").read_text())
    two = json.loads((harness.output / case / "training_summary.json").read_text())
    next_batch = compare_state(one["verification"], two["verification"])
    if one["verification"]["next_batch_rows"] <= 0:
        raise ValueError("Next-batch verification did not inspect a native source batch")
    return {
        "exact_equal": all(record["exact_equal"] for record in files.values())
        and next_batch["exact_equal"],
        "native_files": files,
        "next_batch": next_batch,
        "next_batch_sha256": two["verification"]["next_batch_sha256"],
    }


def verification_config(output: Path) -> Path:
    config = yaml.safe_load((PACKAGE / "config" / "production.yaml").read_text())
    config.update(num_sanity_val_steps=0, validate_before_training=False)
    config["recovery"]["progress_interval"] = 1
    path = output / "verification_config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def run_proof(harness: Harness) -> dict:
    attempt(harness, "baseline")
    attempt(harness, "pause", stop_after=3)
    attempt(harness, "pause", resume=True)
    attempt(harness, "signal", trigger="signal")
    attempt(harness, "signal", resume=True)
    attempt(harness, "kill", trigger="kill")
    attempt(harness, "kill", resume=True)
    baseline, receipt = native_checkpoint(harness.output / "baseline")
    comparisons = {
        case: compare_case(harness, case, baseline, receipt) for case in ("pause", "signal", "kill")
    }
    return {
        "schema_version": 1,
        "status": "passed"
        if all(case["exact_equal"] for case in comparisons.values())
        else "different",
        "tracking": "local_only_untracked",
        "successful_updates": 6,
        "batch_size": harness.batch_size,
        "configuration_sha256": file_sha256(harness.config),
        "verification_overrides": {
            "num_sanity_val_steps": 0,
            "validate_before_training": False,
            "progress_interval": 1,
            "checkpoint_seconds": 0.1,
        },
        "attempts": harness.attempts,
        "comparisons": comparisons,
    }


@app.command()
def main(
    train_path: Annotated[str, typer.Option(...)],
    valid_path: Annotated[str, typer.Option(...)],
    residues_path: Annotated[Path, typer.Option(..., exists=True)],
    preflight_receipt: Annotated[Path, typer.Option(..., exists=True)],
    output_dir: Annotated[Path, typer.Option(...)],
    batch_size: Annotated[int, typer.Option(min=1)] = 128,
    max_seconds: Annotated[int, typer.Option(min=120, max=650)] = 650,
) -> None:
    verify_snapshot(PACKAGE.parents[1])
    output_dir = validate_output_directory(output_dir, train_path, valid_path, residues_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    harness = Harness(
        output_dir,
        verification_config(output_dir),
        train_path,
        valid_path,
        residues_path,
        preflight_receipt,
        batch_size,
        started + max_seconds,
        [],
    )
    try:
        report = run_proof(harness)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        report = {
            "schema_version": 1,
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "tracking": "local_only_untracked",
            "attempts": harness.attempts,
        }
    report["wall_seconds"] = time.monotonic() - started
    atomic_write_json(output_dir / "recovery_verification.json", report)
    print(
        json.dumps(
            {"status": report["status"], "report": str(output_dir / "recovery_verification.json")}
        )
    )
    raise typer.Exit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    app()
