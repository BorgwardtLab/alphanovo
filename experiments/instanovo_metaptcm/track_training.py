"""Keep one authenticated W&B run across checkpointed SLURM attempts."""

import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
import wandb
from experiments.instanovo_metaptcm.freeze_source import verify_snapshot
from experiments.instanovo_metaptcm.recovery_io import (
    atomic_write_json,
    exclusive_lock,
    file_sha256,
)
from experiments.instanovo_metaptcm.run_paths import validate_output_directory
from experiments.instanovo_metaptcm.track_trial import flatten_scalars
from omegaconf import OmegaConf

OWNER = "pjhartout"
LEDGER_NAME = "tracking_state.json"
app = typer.Typer(pretty_exceptions_enable=False)


def installed_identity() -> dict:
    """Fingerprint installed versions and the actual pinned native implementation."""
    packages = {}
    for index, distribution in enumerate(importlib.metadata.distributions()):
        if index >= 10000:
            raise ValueError("Installed distributions exceed the bounded identity inventory")
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        packages[distribution.metadata["Name"].lower()] = {
            "version": distribution.version,
            "commit": direct.get("vcs_info", {}).get("commit_id"),
        }
    native = importlib.metadata.distribution("instanovo")
    sources = {}
    for index, relative in enumerate(native.files):
        if index >= 10000:
            raise ValueError("Native files exceed the bounded identity inventory")
        if relative.parts[0] == "instanovo" and relative.suffix in {".py", ".yaml", ".json"}:
            sources[str(relative)] = file_sha256(Path(native.locate_file(relative)))
    return {"python": list(sys.version_info[:3]), "packages": packages, "native_source": sources}


def runtime_identity(config: Path | None) -> dict:
    """Bind retries to source, default or explicit config, lockfile, and installed dependencies."""
    root = Path(__file__).parent
    snapshot = root.parents[1]
    verify_snapshot(snapshot)
    names = (
        "track_training.py",
        "track_trial.py",
        "train_resumable.py",
        "train_trial.py",
        "local_only.py",
        "recovery_io.py",
        "run_paths.py",
        "checkpoint_store.py",
        "pyproject.toml",
        "uv.lock",
    )
    sources = {name: file_sha256(root / name) for name in names}
    stream = root / "recovery_stream.py"
    if stream.exists():
        sources[stream.name] = file_sha256(stream)
    actual_config = config if config is not None else root / "config" / "production.yaml"
    return {
        "source": sources,
        "snapshot_manifest_sha256": file_sha256(snapshot / "source_manifest.json"),
        "config_sha256": file_sha256(actual_config),
        "installed": installed_identity(),
    }


def science_metadata(config: Path | None, batch_size: int, total_steps: int) -> dict:
    """Read the selected corpus label and stopping criterion before authentication."""
    actual_config = (
        config if config is not None else Path(__file__).parent / "config" / "production.yaml"
    )
    selected = OmegaConf.load(actual_config)
    label = selected.trial.dataset_label
    target = selected.recovery.target_presentations
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Training configuration requires a nonempty dataset label")
    if target is not None:
        if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
            raise ValueError("Presentation target must be a positive integer or null")
        if target != batch_size * total_steps:
            raise ValueError("Presentation target differs from nominal steps times batch size")
    assert label.strip()
    assert target is None or target > 0
    return {
        "dataset_label": label,
        "budget_criterion": (
            "spectrum_presentations" if target is not None else "successful_optimizer_updates"
        ),
        "target_presentations": target,
        "nominal_total_steps": total_steps,
    }


def load_ledger(path: Path, entity: str, project: str, plan: dict) -> dict | None:
    """Reject identity and training-plan changes before contacting W&B."""
    if entity != OWNER:
        raise PermissionError("Tracking requires the owner's personal workspace")
    if not project or "/" in project:
        raise ValueError("A single W&B project name is required")
    if not path.exists():
        return None
    ledger = json.loads(path.read_text())
    expected = {"entity": entity, "project": project, "authenticated_username": OWNER}
    if any(ledger[key] != value for key, value in expected.items()):
        raise PermissionError("Tracking ledger belongs to a different account or project")
    if ledger["plan"] != plan or ledger["schema_version"] != 1:
        raise ValueError("Tracking ledger does not match the training plan")
    if not ledger["run_id"] or not ledger["tracking_nonce"]:
        raise ValueError("Tracking ledger has no reserved run identity")
    return ledger


def resume_policy(api: Any, ledger: dict, fresh: bool) -> str:
    """Recover the crash window between reserving an ID and confirming initialization."""
    if fresh:
        return "never"
    if ledger["remote_initialized"]:
        return "must"
    runs = api.runs(
        path=f"{ledger['entity']}/{ledger['project']}",
        filters={"name": ledger["run_id"]},
        per_page=1,
    )
    remote = next(iter(runs), None)
    if remote is None:
        return "never"
    if remote.id != ledger["run_id"] or remote.config["tracking_nonce"] != ledger["tracking_nonce"]:
        raise PermissionError("Reserved W&B ID identifies a different run")
    return "must"


@dataclass
class TrackingSession:
    """Bind uploads and their persisted cursor to the verified personal run."""

    run: Any
    ledger_path: Path
    ledger: dict

    def persist(self) -> None:
        atomic_write_json(self.ledger_path, self.ledger)

    def log_progress(self, record: dict) -> None:
        step = record["global_step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Progress requires a nonnegative integer global_step")
        if step <= self.ledger["last_logged_global_step"]:
            return
        metrics = flatten_scalars(record, "train")
        self.run.log(metrics, step=step, commit=True)
        self.ledger["last_logged_global_step"] = step
        self.persist()

    def finish(self, result: int, output: Path) -> None:
        summary = output / "training_summary.json"
        if summary.exists():
            self.run.summary.update(flatten_scalars(json.loads(summary.read_text()), "training"))
        self.run.summary["process/exit_code"] = result
        self.run.summary["process/paused"] = int(result == 75)
        self.ledger["status"] = (
            "paused" if result == 75 else "complete" if result == 0 else "failed"
        )
        self.persist()
        if result == 75:
            self.run.mark_preempting()
        self.run.finish(exit_code=0 if result in {0, 75} else result)


def start_tracking(
    output: Path, entity: str, project: str, plan: dict, resume: str
) -> TrackingSession:
    """Reserve and initialize one recoverable run after checking account ownership."""
    path = output / LEDGER_NAME
    ledger = load_ledger(path, entity, project, plan)
    if ledger is not None and resume == "none":
        raise FileExistsError("Fresh training cannot overwrite an existing tracking ledger")
    api = wandb.Api(overrides={"base_url": "https://api.wandb.ai"}, timeout=20)
    if api.viewer.username != OWNER:
        raise PermissionError("W&B credentials belong to a different user")
    fresh = ledger is None
    if fresh:
        ledger = {
            "schema_version": 1,
            "entity": entity,
            "project": project,
            "authenticated_username": OWNER,
            "run_id": wandb.util.generate_id(),
            "tracking_nonce": uuid.uuid4().hex,
            "remote_initialized": False,
            "last_logged_global_step": -1,
            "status": "reserved",
            "plan": plan,
        }
        atomic_write_json(path, ledger)
    policy = resume_policy(api, ledger, fresh)
    settings = wandb.Settings(
        base_url="https://api.wandb.ai",
        console="off",
        disable_git=True,
        disable_code=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
        disable_job_creation=True,
        save_code=False,
        init_timeout=60,
    )
    run = wandb.init(
        entity=entity,
        project=project,
        id=ledger["run_id"],
        resume=policy,
        mode="online",
        dir=str(output),
        name=f"instanovo-{output.name}",
        job_type="resumable-training",
        settings=settings,
        config={
            "model": "InstaNovo 1.2.2",
            "initialization": "from_scratch",
            "dataset": plan["dataset_label"],
            "budget_criterion": plan["budget_criterion"],
            "target_presentations": plan["target_presentations"],
            "nominal_total_steps": plan["nominal_total_steps"],
            "batch_size": plan["batch_size"],
            "total_steps": plan["total_steps"],
            "tracking_username": OWNER,
            "tracking_nonce": ledger["tracking_nonce"],
            "artifacts_uploaded": False,
        },
    )
    if run.id != ledger["run_id"]:
        run.finish(exit_code=1)
        raise RuntimeError("W&B did not preserve the reserved run ID")
    ledger.update(remote_initialized=True, status="active", url=run.url)
    ledger["last_logged_global_step"] = max(ledger["last_logged_global_step"], run.step - 1)
    session = TrackingSession(run, path, ledger)
    session.persist()
    return session


def send_progress(session: TrackingSession, path: Path, offset: int) -> int:
    """Consume only complete JSON lines, skipping previously logged global steps."""
    if not path.exists():
        return offset
    with path.open() as stream:
        stream.seek(offset)
        for _ in range(100000):
            line_start = stream.tell()
            line = stream.readline()
            if not line:
                return stream.tell()
            if not line.endswith("\n"):
                return line_start
            session.log_progress(json.loads(line))
    raise ValueError("Progress records exceed the bounded polling limit")


class SignalRelay:
    """Forward graceful stop requests without interrupting checkpoint serialization."""

    def __init__(self, process: Any, grace_seconds: int) -> None:
        self.process = process
        self.grace_seconds = grace_seconds
        self.stop_deadline = None
        self.previous = {}

    def request(self, signum: int, frame: Any = None) -> None:
        if self.stop_deadline is None:
            self.stop_deadline = time.monotonic() + self.grace_seconds
        if self.process.poll() is None:
            self.process.send_signal(signum)

    def install(self) -> None:
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            self.previous[signum] = signal.signal(signum, self.request)

    def restore(self) -> None:
        for signum, handler in self.previous.items():
            signal.signal(signum, handler)


def child_environment() -> dict[str, str]:
    environment = dict(os.environ)
    for name in (
        "S3_ENDPOINT",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AICHOR_LOGS_PATH",
        "AICHOR_OUTPUT_PATH",
        "NEPTUNE_API_TOKEN",
        "WANDB_API_KEY",
    ):
        environment.pop(name, None)
    environment.update(
        WANDB_MODE="disabled",
        NEPTUNE_MODE="offline",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    return environment


def force_stop_child(process: Any) -> None:
    """Stop the owned native child and workers that inherited its training lock."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=30)


def stop_child(process: Any, grace_seconds: int) -> None:
    """Allow a full checkpoint grace period before enforcing the process bound."""
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGUSR1)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        force_stop_child(process)


def watch_training(
    session: TrackingSession, command: list[str], output: Path, max_seconds: int, grace_seconds: int
) -> int:
    """Bound one attempt and give preemption signals time to commit a checkpoint."""
    process = subprocess.Popen(command, env=child_environment(), start_new_session=True)
    relay = SignalRelay(process, grace_seconds)
    relay.install()
    deadline = time.monotonic() + max_seconds
    offset = 0
    try:
        for _ in range((max_seconds + grace_seconds) // 2 + 2):
            offset = send_progress(session, output / "progress.jsonl", offset)
            if process.poll() is not None:
                send_progress(session, output / "progress.jsonl", offset)
                return process.returncode
            now = time.monotonic()
            if now >= deadline and relay.stop_deadline is None:
                relay.request(signal.SIGUSR1)
            if relay.stop_deadline is not None and now >= relay.stop_deadline:
                force_stop_child(process)
                raise TimeoutError("Training exceeded its checkpoint grace period")
            time.sleep(2)
        raise TimeoutError("Training exceeded the bounded polling limit")
    except BaseException:
        stop_child(process, grace_seconds)
        raise
    finally:
        relay.restore()


def child_command(
    train_path: str,
    valid_path: str,
    residues_path: Path,
    preflight_receipt: Path,
    output: Path,
    batch_size: int,
    total_steps: int,
    resume: str,
    checkpoint_seconds: int,
    max_seconds: int,
    stop_after_steps: int | None,
    config: Path | None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "experiments.instanovo_metaptcm.local_only",
        str(Path(__file__).with_name("train_resumable.py")),
        "--train-path",
        train_path,
        "--valid-path",
        valid_path,
        "--residues-path",
        str(residues_path),
        "--preflight-receipt",
        str(preflight_receipt),
        "--output-dir",
        str(output),
        "--batch-size",
        str(batch_size),
        "--total-steps",
        str(total_steps),
        "--resume",
        resume,
        "--checkpoint-seconds",
        str(checkpoint_seconds),
        "--max-seconds",
        str(max_seconds),
    ]
    if stop_after_steps is not None:
        command.extend(["--stop-after-steps", str(stop_after_steps)])
    if config is not None:
        command.extend(["--config", str(config)])
    return command


@app.command()
def main(
    train_path: Annotated[str, typer.Option()],
    valid_path: Annotated[str, typer.Option()],
    residues_path: Annotated[Path, typer.Option(exists=True)],
    preflight_receipt: Annotated[Path, typer.Option(exists=True)],
    output_dir: Annotated[Path, typer.Option()],
    total_steps: Annotated[int, typer.Option(min=1)],
    batch_size: Annotated[int, typer.Option(min=1)] = 128,
    resume: str = "auto",
    checkpoint_seconds: Annotated[int, typer.Option(min=1)] = 3600,
    max_seconds: Annotated[int, typer.Option(min=1)] = 85500,
    checkpoint_grace_seconds: Annotated[int, typer.Option(min=60)] = 240,
    stop_after_steps: Annotated[int | None, typer.Option(min=1)] = None,
    config: Annotated[Path | None, typer.Option(exists=True)] = None,
    entity: str = OWNER,
    project: str = "instanovo-metaptcm",
) -> None:
    """Create or resume the same personal W&B run and a native training checkpoint."""
    output_dir = validate_output_directory(output_dir, train_path, valid_path, residues_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        **science_metadata(config, batch_size, total_steps),
        "train_path": train_path,
        "valid_path": valid_path,
        "residues_sha256": file_sha256(residues_path),
        "preflight_sha256": file_sha256(preflight_receipt),
        "runtime": runtime_identity(config),
        "batch_size": batch_size,
        "total_steps": total_steps,
    }
    command = child_command(
        train_path,
        valid_path,
        residues_path,
        preflight_receipt,
        output_dir,
        batch_size,
        total_steps,
        resume,
        checkpoint_seconds,
        max_seconds,
        stop_after_steps,
        config,
    )
    with exclusive_lock(output_dir / "tracking.lock"):
        session = start_tracking(output_dir, entity, project, plan, resume)
        result = 1
        try:
            result = watch_training(
                session, command, output_dir, max_seconds, checkpoint_grace_seconds
            )
        finally:
            session.finish(result, output_dir)
    if result not in {0, 75}:
        raise typer.Exit(result)
    if result == 75:
        raise typer.Exit(75)


if __name__ == "__main__":
    app()
