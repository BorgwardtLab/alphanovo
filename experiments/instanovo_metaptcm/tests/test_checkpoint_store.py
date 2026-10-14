"""Failure injection for atomic publication around native framework checkpoints."""

import json
import os
from pathlib import Path

import pytest
from experiments.instanovo_metaptcm import checkpoint_store, recovery_io
from experiments.instanovo_metaptcm.checkpoint_store import CheckpointStore


def write_native_files(folder: Path) -> None:
    """Represent the independent files produced by a native state writer."""
    (folder / "model.safetensors").write_bytes(b"model state")
    (folder / "optimizer.bin").write_bytes(b"Adam state")
    (folder / "random_states_0.pkl").write_bytes(b"RNG state")


def test_pointer_failure_preserves_last_complete_native_checkpoint(tmp_path, monkeypatch) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    previous = store.save(write_native_files, 3)
    original = checkpoint_store.atomic_write_json

    def fail_pointer(path: Path, data: dict) -> None:
        if path.name == "latest.json":
            raise OSError("Injected pointer failure")
        original(path, data)

    monkeypatch.setattr(checkpoint_store, "atomic_write_json", fail_pointer)
    with pytest.raises(OSError, match="Injected"):
        store.save(write_native_files, 4)
    assert store.load() == previous
    assert store.completed_updates == 3


def test_interrupted_native_write_preserves_previous_generation(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    previous = store.save(write_native_files, 3)

    def interrupted_writer(folder: Path) -> None:
        (folder / "model.safetensors").write_bytes(b"partial")
        raise InterruptedError("Injected interrupted save")

    with pytest.raises(InterruptedError):
        store.save(interrupted_writer, 4)
    assert store.load() == previous
    assert not list(tmp_path.glob(".pending-*"))


@pytest.mark.parametrize("mutation", ["content", "missing", "extra", "symlink"])
def test_native_state_corruption_rejected_before_framework_load(tmp_path, mutation) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    generation = store.save(write_native_files, 3)
    state = generation / "optimizer.bin"
    if mutation == "content":
        state.write_bytes(b"corruption")
    elif mutation == "missing":
        state.unlink()
    elif mutation == "extra":
        (generation / "unexpected.bin").write_bytes(b"extra")
    else:
        state.unlink()
        state.symlink_to(generation / "model.safetensors")
    with pytest.raises(ValueError):
        store.load()
    assert store.loaded_path is None


def test_changed_provenance_rejected_and_generations_retained(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"}, keep=2)
    oldest = store.save(write_native_files, 1)
    middle = store.save(write_native_files, 2)
    newest = store.save(write_native_files, 3)
    assert not oldest.exists()
    assert middle.exists()
    assert store.load() == newest
    with pytest.raises(ValueError, match="changed"):
        CheckpointStore(tmp_path, {"source": "different"}).load()


def test_crash_staging_ignored_then_reclaimed(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    previous = store.save(write_native_files, 1)
    incomplete = tmp_path / ".pending-crash"
    incomplete.mkdir()
    (incomplete / "optimizer.bin").write_bytes(b"partial")
    assert store.load() == previous
    newest = store.save(write_native_files, 2)
    assert not incomplete.exists()
    assert store.load() == newest


def test_best_native_checkpoint_survives_latest_retention(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"}, keep=2)
    best = store.save(write_native_files, 1, is_best_checkpoint=True)
    obsolete = store.save(write_native_files, 2)
    store.save(write_native_files, 3)
    newest = store.save(write_native_files, 4)
    pointer = json.loads((tmp_path / "latest.json").read_text())
    assert pointer["best"]["generation"] == best.name
    assert best.exists()
    assert not obsolete.exists()
    assert store.load() == newest


def test_checkpoint_history_ignores_directory_timestamp_order(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    oldest = store.save(write_native_files, 1)
    middle = store.save(write_native_files, 2)
    os.utime(oldest, ns=(999999999999999999, 999999999999999999))
    os.utime(middle, ns=(1, 1))
    newest = store.save(write_native_files, 3)
    assert not oldest.exists()
    assert middle.exists()
    assert store.load() == newest


def test_missing_pointer_never_silently_restarts_training(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    generation = store.save(write_native_files, 1)
    (tmp_path / "latest.json").unlink()
    with pytest.raises(ValueError, match="without a latest pointer"):
        store.load()
    assert store.load(generation) == generation


def test_older_best_state_corruption_rejected_on_latest_resume(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    best = store.save(write_native_files, 1, is_best_checkpoint=True)
    store.save(write_native_files, 2)
    (best / "optimizer.bin").write_bytes(b"corrupted best checkpoint")
    with pytest.raises(ValueError, match="corrupt"):
        store.load()
    assert store.loaded_path is None


def test_second_checkpoint_writer_rejected(tmp_path) -> None:
    store = CheckpointStore(tmp_path, {"source": "fixed"})
    with (
        recovery_io.exclusive_lock(tmp_path / ".checkpoint.lock"),
        pytest.raises(RuntimeError, match="Another process"),
    ):
        store.save(write_native_files, 1)
    assert store.load() is None


def test_atomic_json_failure_does_not_replace_previous_receipt(tmp_path, monkeypatch) -> None:
    path = tmp_path / "receipt.json"
    recovery_io.atomic_write_json(path, {"committed": 1})

    def fail_replace(temporary: Path, destination: Path) -> None:
        raise OSError("Injected replace failure")

    monkeypatch.setattr(recovery_io, "atomic_replace_file", fail_replace)
    with pytest.raises(OSError, match="Injected"):
        recovery_io.atomic_write_json(path, {"committed": 2})
    assert json.loads(path.read_text()) == {"committed": 1}
    assert list(tmp_path.iterdir()) == [path]
