"""Check recovery proof bounds and evidence without GPU work or remote uploads."""

import json
import signal
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from experiments.instanovo_metaptcm import verify_training_recovery as proof
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json, file_sha256
from typer.testing import CliRunner


def harness(tmp_path):
    return proof.Harness(
        tmp_path,
        tmp_path / "config.yaml",
        "train*",
        "valid*",
        tmp_path / "residues.yaml",
        tmp_path / "preflight.json",
        128,
        650,
        [],
    )


def test_child_command_uses_native_local_only_and_checks_next_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(proof.time, "monotonic", lambda: 0)
    plan = harness(tmp_path)
    initial = plan.command("pause", False, 3)
    assert initial[1:3] == ["-m", "experiments.instanovo_metaptcm.local_only"]
    assert initial[initial.index("--total-steps") + 1] == "6"
    assert initial[initial.index("--batch-size") + 1] == "128"
    assert "--verify-next-batch" not in initial
    resumed = plan.command("pause", True, None)
    assert resumed[resumed.index("--resume") + 1] == "auto"
    assert "--verify-next-batch" in resumed
    assert "--verify-next-batch" in plan.command("baseline", False, None)


def test_child_command_keeps_cleanup_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(proof.time, "monotonic", lambda: 590)
    with pytest.raises(TimeoutError, match="no child runtime"):
        harness(tmp_path).command("baseline", False, None)


def publish_checkpoint(tmp_path, step):
    root = tmp_path / "checkpoints"
    generation = root / f"checkpoint-{step:012d}-test"
    generation.mkdir(parents=True)
    receipt = generation / "complete.json"
    atomic_write_json(receipt, {"completed_updates": step})
    atomic_write_json(
        root / "latest.json",
        {"generation": generation.name, "receipt_sha256": file_sha256(receipt)},
    )


def test_crash_trigger_requires_receipt_hash_and_complete_progress(tmp_path):
    publish_checkpoint(tmp_path, 2)
    progress = tmp_path / "progress.jsonl"
    progress.write_text('{"global_step":1}\n{"global_step":2}')
    assert proof.committed_step(tmp_path) is None
    with progress.open("a") as stream:
        stream.write("\n")
    assert proof.committed_step(tmp_path) == 2
    generation = json.loads((tmp_path / "checkpoints" / "latest.json").read_text())["generation"]
    (tmp_path / "checkpoints" / generation / "complete.json").write_text("{}\n")
    with pytest.raises(ValueError, match="different hash"):
        proof.committed_step(tmp_path)


def test_crash_trigger_rejects_completed_training(tmp_path):
    publish_checkpoint(tmp_path, 6)
    (tmp_path / "progress.jsonl").write_text('{"global_step":6}\n')
    assert proof.committed_step(tmp_path) is None


def test_hard_kill_targets_only_the_owned_child_group(monkeypatch):
    killed, waits = [], []
    child = SimpleNamespace(
        pid=123456, poll=lambda: None, wait=lambda **kwargs: waits.append(kwargs)
    )
    monkeypatch.setattr(proof.os, "killpg", lambda pid, signum: killed.append((pid, signum)))
    proof.kill_owned_group(child)
    assert killed == [(123456, signal.SIGKILL)]
    assert waits == [{"timeout": 20}]


def test_signal_trigger_forwards_to_parent_after_durable_checkpoint(monkeypatch, tmp_path):
    clock, sent = [0], []
    plan = harness(tmp_path)
    child = SimpleNamespace(
        poll=lambda: 75 if sent else None, send_signal=lambda signum: sent.append(signum)
    )
    monkeypatch.setattr(proof.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        proof.time, "sleep", lambda duration: clock.__setitem__(0, clock[0] + duration)
    )
    monkeypatch.setattr(proof, "committed_step", lambda output: 2)
    record = proof.await_attempt(plan, child, "signal", "signal")
    assert sent == [signal.SIGUSR1]
    assert record["exit_code"] == 75
    assert record["trigger"] == {"kind": "signal", "committed_step": 2}


def test_state_comparison_checks_rng_and_reports_cuda_difference_without_tolerance():
    one = {
        "model": torch.tensor([1.0, 2.0]),
        "rng": np.array([4, 5], dtype=np.uint32),
        "optimizer": {"steps": 6},
        "cursor": (6, "sample"),
    }
    assert proof.compare_state(one, one)["exact_equal"]
    two = {**one, "model": torch.tensor([1.0, 2.01])}
    comparison = proof.compare_state(one, two)
    assert not comparison["exact_equal"]
    assert comparison["mismatched_nodes"] == 1
    assert comparison["differences"][0]["path"] == "state/model"
    assert comparison["differences"][0]["max_absolute_difference"] == pytest.approx(0.01)
    changed_rng = {**one, "rng": np.array([4, 6], dtype=np.uint32)}
    assert not proof.compare_state(one, changed_rng)["exact_equal"]


def test_verification_config_preserves_published_recipe(monkeypatch, tmp_path):
    source = proof.PACKAGE
    result = proof.verification_config(tmp_path)
    original = proof.yaml.safe_load((source / "config" / "production.yaml").read_text())
    verified = proof.yaml.safe_load(result.read_text())
    assert original["model"] == verified["model"]
    for key in (
        "learning_rate",
        "warmup_iters",
        "lr_scheduler",
        "train_batch_size",
        "num_workers",
        "shuffle_buffer_size",
        "force_fp32",
    ):
        assert original[key] == verified[key]
    assert verified["num_sanity_val_steps"] == 0
    assert not verified["validate_before_training"]
    assert verified["recovery"]["progress_interval"] == 1


def test_cli_requires_explicit_inputs_and_has_650_second_ceiling():
    runner = CliRunner()
    result = runner.invoke(proof.app, ["--help"])
    assert result.exit_code == 0
    for name in ("--train-path", "--valid-path", "--preflight-receipt", "--output-dir"):
        assert name in result.output
    result = runner.invoke(proof.app, ["--max-seconds", "651"])
    assert result.exit_code == 2
