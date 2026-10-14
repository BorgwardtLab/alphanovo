"""Atomic generations around the training framework's native checkpoint interface."""

import json
import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path

from experiments.instanovo_metaptcm.recovery_io import (
    atomic_write_json,
    exclusive_lock,
    file_sha256,
    fsync_directory,
)

MAX_STATE_FILES = 128
MAX_GENERATIONS = 128


def state_files(directory: Path) -> list[Path]:
    """Limit checkpoint traversal and refuse indirect or incomplete state files."""
    entries = list(directory.iterdir())
    if not 1 <= len(entries) <= MAX_STATE_FILES:
        raise ValueError("Native checkpoint file count is outside its supported bounds")
    files = []
    for path in entries:
        if path.name == "complete.json":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError("Native checkpoint requires regular, direct state files")
        files.append(path)
    if not files:
        raise ValueError("Native checkpoint contains no training state")
    return sorted(files)


class CheckpointStore:
    """Publish complete native checkpoints while retaining the last valid generation."""

    def __init__(self, root: Path, provenance: dict, keep: int = 2) -> None:
        if not 2 <= keep <= 32:
            raise ValueError("Keep between two and thirty-two checkpoint generations")
        self.root = Path(root).resolve()
        self.provenance = json.loads(json.dumps(provenance, sort_keys=True, allow_nan=False))
        self.keep = keep
        self.loaded_path: Path | None = None
        self.completed_updates: int | None = None

    def save(
        self,
        writer: Callable[[Path], object],
        completed_updates: int,
        *,
        is_best_checkpoint: bool = False,
    ) -> Path:
        """Let the native writer serialize into staging, then publish it atomically."""
        if isinstance(completed_updates, bool) or not isinstance(completed_updates, int):
            raise TypeError("Checkpoint requires an integer completed update count")
        if completed_updates < 0:
            raise ValueError("Checkpoint requires a nonnegative completed update count")
        self.root.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.root / ".checkpoint.lock"):
            self._clear_pending()
            pointer = self.root / "latest.json"
            previous = json.loads(pointer.read_text()) if pointer.exists() else None
            previous_best = previous["best"] if previous is not None else None
            token = uuid.uuid4().hex
            temporary = self.root / f".pending-{token}"
            generation = self.root / f"checkpoint-{completed_updates:012d}-{token}"
            temporary.mkdir()
            try:
                writer(temporary)
                receipt = self._receipt(temporary, completed_updates)
                atomic_write_json(temporary / "complete.json", receipt)
                fsync_directory(temporary)
                os.replace(temporary, generation)
                fsync_directory(self.root)
                reference = {
                    "generation": generation.name,
                    "receipt_sha256": file_sha256(generation / "complete.json"),
                }
                best = reference if is_best_checkpoint else previous_best
                best_path = self._verify_reference(best) if best is not None else None
                recent = [reference]
                if previous is not None:
                    recent.extend(previous["recent"][: self.keep - 1])
                atomic_write_json(pointer, {**reference, "best": best, "recent": recent})
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            self._prune(generation, best_path, recent)
            return generation

    def _receipt(self, directory: Path, completed_updates: int) -> dict:
        files = {}
        for path in state_files(directory):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            files[path.name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
        return {
            "schema_version": 1,
            "completed_updates": completed_updates,
            "provenance": self.provenance,
            "files": files,
        }

    def load(self, resume: str | Path = "auto") -> Path | None:
        """Verify all files before returning a folder for the native load_state call."""
        self.loaded_path = None
        self.completed_updates = None
        if str(resume) == "none":
            return None
        if str(resume) == "auto":
            pointer = self.root / "latest.json"
            if not pointer.exists():
                if any(self.root.glob("checkpoint-*/complete.json")):
                    raise ValueError("Checkpoint generations exist without a latest pointer")
                return None
            reference = json.loads(pointer.read_text())
            generation = self._verify_reference(reference)
            if reference["best"] is not None:
                best = self._verify_reference(reference["best"])
                if best != generation:
                    self._verify_state(best)
        else:
            generation = self._generation(resume)
        receipt = self._verify_state(generation)
        self.loaded_path = generation
        self.completed_updates = receipt["completed_updates"]
        return generation

    def _verify_state(self, generation: Path) -> dict:
        receipt_path = generation / "complete.json"
        if receipt_path.is_symlink():
            raise ValueError("Checkpoint receipt must not be a symlink")
        receipt = json.loads(receipt_path.read_text())
        if receipt["schema_version"] != 1 or receipt["provenance"] != self.provenance:
            raise ValueError("Checkpoint inputs, configuration or implementation changed")
        step = receipt["completed_updates"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Checkpoint receipt has an invalid completed update count")
        actual = {path.name: path for path in state_files(generation)}
        if actual.keys() != receipt["files"].keys():
            raise ValueError("Native checkpoint file set changed")
        for name, path in actual.items():
            expected = receipt["files"][name]
            if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
                raise ValueError(f"Native checkpoint state is corrupt: {name}")
        return receipt

    def _verify_reference(self, reference: dict) -> Path:
        generation = self._generation(reference["generation"])
        receipt = generation / "complete.json"
        if receipt.is_symlink() or file_sha256(receipt) != reference["receipt_sha256"]:
            raise ValueError("Checkpoint receipt is corrupt")
        return generation

    def _generation(self, source: str | Path) -> Path:
        candidate = Path(source)
        candidate = candidate if candidate.is_absolute() else self.root / candidate
        if candidate.is_symlink():
            raise ValueError("Checkpoint generations must not be symlinks")
        candidate = candidate.resolve(strict=True)
        if candidate.parent != self.root or not candidate.name.startswith("checkpoint-"):
            raise ValueError("Checkpoint generation must belong to this local store")
        if not candidate.is_dir():
            raise ValueError("Checkpoint generation must be a directory")
        return candidate

    def _clear_pending(self) -> None:
        pending = list(self.root.glob(".pending-*"))
        if len(pending) > MAX_GENERATIONS:
            raise ValueError("Incomplete checkpoint count exceeds the recovery bound")
        for path in pending:
            if path.is_symlink() or not path.is_dir():
                raise ValueError("Incomplete checkpoint staging must be a local directory")
            shutil.rmtree(path)
        if pending:
            fsync_directory(self.root)

    def _prune(self, active: Path, best: Path | None, recent: list[dict]) -> None:
        candidates = list(self.root.glob("checkpoint-*"))
        if len(candidates) > MAX_GENERATIONS:
            raise ValueError("Checkpoint generation count exceeds the bounded retention limit")
        candidates = [self._generation(path) for path in candidates]
        retained = {self._verify_reference(reference) for reference in recent}
        assert active in retained
        assert len(retained) <= self.keep
        if best is not None:
            retained.add(best)
        for path in candidates:
            if path not in retained:
                shutil.rmtree(path)
        fsync_directory(self.root)
