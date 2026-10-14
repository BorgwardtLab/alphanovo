"""Verify account ownership, persistent run IDs, and safe checkpointed pauses."""

import json
import signal
import subprocess
from types import SimpleNamespace

import pytest
from experiments.instanovo_metaptcm import track_training as tracker
from experiments.instanovo_metaptcm.recovery_io import exclusive_lock
from typer.testing import CliRunner


class FakeRun:
    def __init__(self, backend, run_id, step):
        self.backend = backend
        self.id = run_id
        self.step = step
        self.url = f"https://wandb.ai/pjhartout/project/runs/{run_id}"
        self.summary = {}

    def log(self, metrics, *, step, commit):
        assert commit
        self.backend.logs.append((step, metrics))
        self.step = step + 1
        self.backend.remote[self.id].step = self.step

    def mark_preempting(self):
        self.backend.preemptions += 1

    def finish(self, *, exit_code):
        self.backend.finished.append(exit_code)


class FakeBackend:
    def __init__(self, output):
        self.output = output
        self.username = tracker.OWNER
        self.api_calls = 0
        self.initializations = []
        self.remote = {}
        self.logs = []
        self.finished = []
        self.preemptions = 0
        self.fail_init = False

    def api(self, **kwargs):
        self.api_calls += 1
        return SimpleNamespace(viewer=SimpleNamespace(username=self.username), runs=self.runs)

    def runs(self, *, path, filters, per_page):
        assert path == "pjhartout/project"
        assert per_page == 1
        return [self.remote[filters["name"]]] if filters["name"] in self.remote else []

    def initialize(self, **kwargs):
        ledger = json.loads((self.output / tracker.LEDGER_NAME).read_text())
        assert ledger["run_id"] == kwargs["id"]
        assert kwargs["config"]["tracking_nonce"] == ledger["tracking_nonce"]
        settings = kwargs["settings"]
        assert settings.console == "off" and settings.disable_git and settings.disable_code
        assert settings.disable_job_creation and settings.x_disable_machine_info
        assert settings.x_disable_stats and not settings.save_code
        self.initializations.append(kwargs)
        if kwargs["id"] not in self.remote:
            self.remote[kwargs["id"]] = SimpleNamespace(
                id=kwargs["id"], config=kwargs["config"], step=0
            )
        if self.fail_init:
            raise RuntimeError("simulated crash after remote creation")
        return FakeRun(self, kwargs["id"], self.remote[kwargs["id"]].step)


@pytest.fixture
def backend(monkeypatch, tmp_path):
    service = FakeBackend(tmp_path)
    monkeypatch.setattr(tracker.wandb, "Api", service.api)
    monkeypatch.setattr(tracker.wandb, "init", service.initialize)
    monkeypatch.setattr(tracker.wandb.util, "generate_id", lambda: "fixed-id")
    return service


@pytest.fixture
def plan():
    return {
        "batch_size": 2,
        "total_steps": 6,
        "dataset_label": "MetaPTCM v0.8.3_ptmsplit/train_peptdeep_bootstrap_5",
        "budget_criterion": "spectrum_presentations",
        "target_presentations": 12,
        "nominal_total_steps": 6,
    }


def start(backend, plan, resume="auto"):
    return tracker.start_tracking(backend.output, tracker.OWNER, "project", plan, resume)


def test_wrong_authenticated_user_has_no_upload_or_ledger(backend, plan):
    backend.username = "different-user"
    with pytest.raises(PermissionError, match="different user"):
        start(backend, plan)
    assert backend.initializations == []
    assert not (backend.output / tracker.LEDGER_NAME).exists()


def test_remote_configuration_uses_selected_corpus_and_budget(backend, plan):
    start(backend, plan)
    config = backend.initializations[0]["config"]
    assert config["dataset"] == plan["dataset_label"]
    assert config["budget_criterion"] == "spectrum_presentations"
    assert config["target_presentations"] == 12
    assert config["nominal_total_steps"] == config["total_steps"] == 6
    assert not config["artifacts_uploaded"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset_label", "MetaPTCM v0.8.3_holdout10/train_peptdeep_bootstrap_5"),
        ("budget_criterion", "successful_optimizer_updates"),
        ("target_presentations", None),
        ("nominal_total_steps", 7),
    ],
)
def test_changed_science_metadata_fails_before_auth(backend, plan, key, value):
    start(backend, plan)
    with pytest.raises(ValueError, match="training plan"):
        start(backend, {**plan, key: value})
    assert backend.api_calls == 1
    assert len(backend.initializations) == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("entity", "different-user"),
        ("authenticated_username", "different-user"),
        ("project", "different-project"),
    ],
)
def test_ledger_identity_mismatch_rejected_before_auth(backend, plan, key, value):
    session = start(backend, plan)
    session.ledger[key] = value
    session.persist()
    previous = backend.api_calls
    with pytest.raises(PermissionError, match="different account or project"):
        start(backend, plan)
    assert backend.api_calls == previous
    assert len(backend.initializations) == 1


def test_pause_and_resume_keep_id_and_deduplicate_partial_progress(backend, plan):
    session = start(backend, plan)
    path = backend.output / "progress.jsonl"
    path.write_text('{"global_step":1,"loss":3.0}\n{"global_step":2,"loss":2.0}')
    tracker.send_progress(session, path, 0)
    session.finish(75, backend.output)
    resumed = start(backend, plan)
    assert backend.initializations[0]["resume"] == "never"
    assert backend.initializations[1]["resume"] == "must"
    assert session.run.id == resumed.run.id == "fixed-id"
    assert resumed.ledger["last_logged_global_step"] == 1
    with path.open("a") as stream:
        stream.write('\n{"global_step":3,"loss":1.0}\n')
    tracker.send_progress(resumed, path, 0)
    assert [step for step, _ in backend.logs] == [1, 2, 3]
    assert resumed.ledger["last_logged_global_step"] == 3
    assert backend.preemptions == 1
    assert backend.finished == [0]


def test_reserved_id_recovers_crash_after_remote_creation(backend, plan):
    backend.fail_init = True
    with pytest.raises(RuntimeError, match="simulated crash"):
        start(backend, plan)
    ledger = json.loads((backend.output / tracker.LEDGER_NAME).read_text())
    assert ledger["run_id"] == "fixed-id" and not ledger["remote_initialized"]
    backend.fail_init = False
    resumed = start(backend, plan)
    assert resumed.run.id == "fixed-id"
    assert backend.initializations[-1]["resume"] == "must"


def test_reserved_id_recovers_crash_before_remote_creation(backend, plan):
    session = start(backend, plan)
    session.ledger["remote_initialized"] = False
    session.persist()
    backend.remote.clear()
    resumed = start(backend, plan)
    assert resumed.run.id == "fixed-id"
    assert backend.initializations[-1]["resume"] == "never"


def test_fresh_mode_and_changed_plan_cannot_reinitialize(backend, plan):
    start(backend, plan)
    with pytest.raises(FileExistsError, match="Fresh training"):
        start(backend, plan, resume="none")
    with pytest.raises(ValueError, match="training plan"):
        start(backend, {**plan, "total_steps": 7})
    assert len(backend.initializations) == 1
    assert backend.api_calls == 1


def test_remote_step_prevents_replay_after_local_cursor_lag(backend, plan):
    session = start(backend, plan)
    session.log_progress({"global_step": 2, "loss": 2.0})
    session.ledger["last_logged_global_step"] = 0
    session.persist()
    resumed = start(backend, plan)
    resumed.log_progress({"global_step": 2, "loss": 2.0})
    assert resumed.ledger["last_logged_global_step"] == 2
    assert [step for step, _ in backend.logs] == [2]


def test_progress_tracks_finite_exposure_and_skip_counts_without_payloads(backend, plan):
    session = start(backend, plan)
    session.log_progress(
        {
            "global_step": 2,
            "attempted_batches": 3,
            "examples_consumed": 6,
            "skipped_optimizer_updates": 1,
            "spectrum_id": "private-spectrum",
            "invalid_loss": float("nan"),
        }
    )
    assert backend.logs == [
        (
            2,
            {
                "train/global_step": 2,
                "train/attempted_batches": 3,
                "train/examples_consumed": 6,
                "train/skipped_optimizer_updates": 1,
            },
        )
    ]
    assert session.ledger["last_logged_global_step"] == 2


@pytest.mark.parametrize("result", [0, 75])
def test_finish_preserves_terminal_exposure_when_amp_skip_keeps_same_step(backend, plan, result):
    budget = {**plan, "target_presentations": 6, "total_steps": 3, "nominal_total_steps": 3}
    session = start(backend, budget)
    session.log_progress({"global_step": 2, "examples_consumed": 4, "attempted_batches": 2})
    final = {
        "global_step": 2,
        "budget_criterion": "spectrum_presentations",
        "target_presentations": 6,
        "target_updates": 3,
        "completed_updates": 2,
        "examples_consumed": 6,
        "attempted_batches": 3,
        "amp_skipped_batches": 1,
        "status": "complete" if result == 0 else "paused",
    }
    session.log_progress(final)
    (backend.output / "training_summary.json").write_text(json.dumps(final))
    session.finish(result, backend.output)
    assert [step for step, _ in backend.logs] == [2]
    for key in (
        "target_presentations",
        "target_updates",
        "completed_updates",
        "examples_consumed",
        "attempted_batches",
        "amp_skipped_batches",
    ):
        assert session.run.summary[f"training/{key}"] == final[key]
    assert session.run.summary["training/global_step"] == 2
    assert session.run.summary["process/paused"] == int(result == 75)


def test_changed_runtime_identity_fails_before_auth(backend, plan):
    original = {**plan, "runtime": {"source": "original", "dependencies": "pinned"}}
    start(backend, original)
    changed = {**original, "runtime": {"source": "changed", "dependencies": "pinned"}}
    with pytest.raises(ValueError, match="training plan"):
        start(backend, changed)
    assert backend.api_calls == 1
    assert len(backend.initializations) == 1


def test_runtime_identity_covers_default_config_and_native_dependencies(monkeypatch, tmp_path):
    snapshot = tmp_path / "runtime"
    root = snapshot / "experiments" / "instanovo_metaptcm"
    root.mkdir(parents=True)
    (snapshot / "source_manifest.json").write_text("{}\n")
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
    for name in names:
        (root / name).write_text(name)
    (root / "config").mkdir()
    config = root / "config" / "production.yaml"
    config.write_text("batch_size: 128\n")
    monkeypatch.setattr(tracker, "__file__", str(root / "track_training.py"))
    monkeypatch.setattr(tracker, "verify_snapshot", lambda path: {})
    monkeypatch.setattr(tracker, "installed_identity", lambda: {"native_source": "pinned"})
    first = tracker.runtime_identity(None)
    config.write_text("batch_size: 512\n")
    second = tracker.runtime_identity(None)
    assert first["config_sha256"] != second["config_sha256"]
    assert first["source"] == second["source"]
    assert first["installed"] == {"native_source": "pinned"}


@pytest.mark.parametrize("explicit", [False, True])
def test_science_metadata_reads_actual_selected_configuration(monkeypatch, tmp_path, explicit):
    root = tmp_path / "runtime" / "experiments" / "instanovo_metaptcm"
    (root / "config").mkdir(parents=True)
    default = root / "config" / "production.yaml"
    default.write_text(
        "trial:\n  dataset_label: default-corpus\nrecovery:\n  target_presentations: null\n"
    )
    chosen = tmp_path / "selected.yaml"
    chosen.write_text(
        "trial:\n  dataset_label: selected-corpus\nrecovery:\n  target_presentations: 12\n"
    )
    monkeypatch.setattr(tracker, "__file__", str(root / "track_training.py"))
    metadata = tracker.science_metadata(chosen if explicit else None, 2, 6)
    assert metadata["dataset_label"] == ("selected-corpus" if explicit else "default-corpus")
    assert metadata["target_presentations"] == (12 if explicit else None)
    assert metadata["budget_criterion"] == (
        "spectrum_presentations" if explicit else "successful_optimizer_updates"
    )
    assert metadata["nominal_total_steps"] == 6


@pytest.mark.parametrize(
    "label,target", [("''", "12"), ("corpus", "true"), ("corpus", "0"), ("corpus", "11")]
)
def test_invalid_science_metadata_is_rejected(tmp_path, label, target):
    config = tmp_path / "selected.yaml"
    config.write_text(
        f"trial:\n  dataset_label: {label}\nrecovery:\n  target_presentations: {target}\n"
    )
    with pytest.raises(ValueError, match="label|target"):
        tracker.science_metadata(config, 2, 6)


def test_signal_relay_forwards_both_signals_and_keeps_first_grace(monkeypatch):
    clock = SimpleNamespace(now=10.0)
    calls = []
    process = SimpleNamespace(poll=lambda: None, send_signal=calls.append)
    monkeypatch.setattr(tracker.time, "monotonic", lambda: clock.now)
    relay = tracker.SignalRelay(process, 240)
    relay.request(signal.SIGUSR1)
    clock.now = 20.0
    relay.request(signal.SIGTERM)
    assert calls == [signal.SIGUSR1, signal.SIGTERM]
    assert relay.stop_deadline == 250.0


class FakeProcess:
    def __init__(self, clock, exit_at=None):
        self.clock = clock
        self.exit_at = exit_at
        self.returncode = None
        self.signals = []
        self.killed_at = None
        self.wait_timeouts = []

    def poll(self):
        if self.exit_at is not None and self.clock.now >= self.exit_at:
            self.returncode = 75
        return self.returncode

    def send_signal(self, signum):
        self.signals.append((self.clock.now, signum))

    def kill(self):
        self.killed_at = self.clock.now
        self.returncode = -9

    def wait(self, timeout):
        self.wait_timeouts.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake", timeout)
        return self.returncode


@pytest.fixture
def clock(monkeypatch):
    value = SimpleNamespace(now=0.0)
    monkeypatch.setattr(tracker.time, "monotonic", lambda: value.now)
    monkeypatch.setattr(
        tracker.time, "sleep", lambda seconds: setattr(value, "now", value.now + seconds)
    )
    return value


def test_watch_allows_checkpoint_grace_and_returns_pause(backend, plan, clock, monkeypatch):
    process = FakeProcess(clock, exit_at=8)

    def create(*args, **kwargs):
        assert kwargs["start_new_session"]
        return process

    monkeypatch.setattr(tracker.subprocess, "Popen", create)
    result = tracker.watch_training(start(backend, plan), ["fake"], backend.output, 4, 60)
    assert result == 75
    assert process.signals == [(4.0, signal.SIGUSR1)]
    assert process.killed_at is None


def test_watch_enforces_bound_only_after_full_checkpoint_grace(backend, plan, clock, monkeypatch):
    process = FakeProcess(clock)
    process.pid = 123456
    monkeypatch.setattr(tracker.subprocess, "Popen", lambda *args, **kwargs: process)
    groups = []

    def kill_group(pid, signum):
        groups.append((pid, signum))
        process.kill()

    monkeypatch.setattr(tracker.os, "killpg", kill_group)
    with pytest.raises(TimeoutError, match="checkpoint grace"):
        tracker.watch_training(start(backend, plan), ["fake"], backend.output, 4, 60)
    assert process.signals == [(4.0, signal.SIGUSR1)]
    assert process.killed_at == 64.0
    assert groups == [(123456, signal.SIGKILL)]


def test_cli_uses_distinct_lock_and_preserves_paused_identity(backend, monkeypatch):
    monkeypatch.setattr(tracker, "runtime_identity", lambda config: {"source": "fixed"})
    monkeypatch.setattr(tracker, "validate_output_directory", lambda output, *args: output)
    residues = backend.output / "residues.yaml"
    receipt = backend.output / "preflight.json"
    residues.write_text("residues: {}\n")
    receipt.write_text("{}\n")
    config = backend.output / "selected.yaml"
    config.write_text(
        "trial:\n  dataset_label: selected-corpus\nrecovery:\n  target_presentations: 12\n"
    )
    commands = []

    def paused(session, command, output, max_seconds, grace_seconds):
        with (
            pytest.raises(RuntimeError, match="Another process"),
            exclusive_lock(output / "tracking.lock"),
        ):
            pass
        with exclusive_lock(output / "training.lock"):
            commands.append(command)
        return 75

    monkeypatch.setattr(tracker, "watch_training", paused)
    args = [
        "--train-path",
        "train/*.parquet",
        "--valid-path",
        "valid/*.parquet",
        "--residues-path",
        str(residues),
        "--preflight-receipt",
        str(receipt),
        "--output-dir",
        str(backend.output),
        "--total-steps",
        "6",
        "--batch-size",
        "2",
        "--project",
        "project",
        "--stop-after-steps",
        "2",
        "--config",
        str(config),
    ]
    first = CliRunner().invoke(tracker.app, args)
    second = CliRunner().invoke(tracker.app, args)
    assert first.exit_code == second.exit_code == 75, (first.exception, second.exception)
    assert [item["id"] for item in backend.initializations] == ["fixed-id", "fixed-id"]
    assert backend.initializations[-1]["resume"] == "must"
    assert backend.initializations[-1]["config"]["dataset"] == "selected-corpus"
    assert backend.initializations[-1]["config"]["target_presentations"] == 12
    assert commands[0][1:3] == ["-m", "experiments.instanovo_metaptcm.local_only"]
    assert "--total-steps" in commands[0] and "--stop-after-steps" in commands[0]


def test_input_overlap_rejected_before_output_or_auth(backend, monkeypatch):
    source = backend.output / "input"
    (source / "train").mkdir(parents=True)
    (source / "validation").mkdir()
    (source / "train" / "a.parquet").write_text("fixture")
    (source / "validation" / "a.parquet").write_text("fixture")
    residues = source / "residues.yaml"
    residues.write_text("residues: {}\n")
    receipt = source / "preflight.json"
    receipt.write_text("{}\n")
    output = source / "unsafe_output"
    monkeypatch.setattr(
        tracker, "runtime_identity", lambda config: pytest.fail("Reached runtime planning")
    )
    with pytest.raises((ValueError, PermissionError), match="input|source|overlap|read-only"):
        tracker.main(
            train_path=str(source / "train" / "*.parquet"),
            valid_path=str(source / "validation" / "*.parquet"),
            residues_path=residues,
            preflight_receipt=receipt,
            output_dir=output,
            total_steps=6,
            project="project",
        )
    assert not output.exists()
    assert backend.api_calls == 0 and backend.initializations == []
