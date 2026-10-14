"""Measure native FP16 repeatability and checkpoint roundtrip without tolerances."""

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
import typer
from experiments.instanovo_metaptcm.checkpoint_store import MAX_GENERATIONS, state_files
from experiments.instanovo_metaptcm.freeze_source import verify_snapshot
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json, file_sha256
from experiments.instanovo_metaptcm.run_paths import validate_output_directory
from experiments.instanovo_metaptcm.verify_training_recovery import (
    MAX_NODES,
    PACKAGE,
    Harness,
    attempt,
    compare_case,
    compare_state,
    load_native,
    native_checkpoint,
    scalar_difference,
    tensor_difference,
)

app = typer.Typer(pretty_exceptions_enable=False)


def all_leaf_differences(left: Any, right: Any) -> dict:
    """Aggregate every mismatched tensor and scalar, independent of detail truncation."""
    pending = [("state", left, right)]
    result = {
        "exact_equal": True,
        "visited_nodes": 0,
        "mismatched_nodes": 0,
        "max_absolute_difference": 0.0,
        "max_relative_difference": 0.0,
        "nonfinite_difference_nodes": 0,
        "max_absolute_path": None,
        "max_relative_path": None,
        "details": [],
    }
    for index in range(MAX_NODES):
        if not pending:
            return result
        path, one, two = pending.pop()
        result["visited_nodes"] = index + 1
        children, difference = compare_node(path, one, two)
        pending.extend(children)
        if difference:
            result["exact_equal"] = False
            result["mismatched_nodes"] += 1
            update_maxima(result, path, difference)
            if len(result["details"]) < 100:
                result["details"].append({"path": path, **difference})
        if len(pending) > MAX_NODES:
            raise ValueError("Native comparison exceeds its bounded traversal")
    raise ValueError("Native comparison exceeds its bounded traversal")


def compare_node(path: str, one: Any, two: Any) -> tuple[list, dict | None]:
    if isinstance(one, dict) and isinstance(two, dict):
        if one.keys() != two.keys():
            return [], {"kind": "dictionary_keys"}
        return [(f"{path}/{key}", one[key], two[key]) for key in one], None
    if isinstance(one, (list, tuple)) and isinstance(two, type(one)):
        if len(one) != len(two):
            return [], {"kind": "sequence_length"}
        return [
            (f"{path}/{index}", a, b) for index, (a, b) in enumerate(zip(one, two, strict=True))
        ], None
    if isinstance(one, torch.Tensor) and isinstance(two, torch.Tensor):
        return [], tensor_difference(one, two)
    if isinstance(one, np.ndarray) and isinstance(two, np.ndarray):
        return [], tensor_difference(torch.from_numpy(one), torch.from_numpy(two))
    return [], scalar_difference(one, two)


def update_maxima(result: dict, path: str, difference: dict) -> None:
    absolute = difference.get("max_absolute_difference", difference.get("absolute_difference"))
    relative = difference.get("max_relative_difference")
    numeric = difference["kind"] in {"tensor_values", "scalar_values"}
    if (
        numeric
        and absolute is None
        and (difference.get("finite_difference") is False or "absolute_difference" in difference)
    ):
        result["nonfinite_difference_nodes"] += 1
    for field, value in (("absolute", absolute), ("relative", relative)):
        if value is not None and math.isfinite(value) and value > result[f"max_{field}_difference"]:
            result[f"max_{field}_difference"] = value
            result[f"max_{field}_path"] = path


def full_checkpoint_comparison(reference: Path, output: Path, deadline: float) -> dict:
    baseline, receipt = native_checkpoint(reference)
    generation, current = native_checkpoint(output)
    if (
        current["provenance"] != receipt["provenance"]
        or current["files"].keys() != receipt["files"].keys()
    ):
        raise ValueError("Native checkpoint provenance or file set changed")
    files = {}
    for name in sorted(receipt["files"]):
        if time.monotonic() >= deadline:
            raise TimeoutError("Controls reached their bounded comparison deadline")
        files[name] = all_leaf_differences(
            load_native(baseline / name), load_native(generation / name)
        )
    one = json.loads((reference / "training_summary.json").read_text())["verification"]
    two = json.loads((output / "training_summary.json").read_text())["verification"]
    next_batch = compare_state(one, two)
    return {
        "exact_equal": all(record["exact_equal"] for record in files.values())
        and next_batch["exact_equal"],
        "native_files": files,
        "next_batch": next_batch,
        "next_batch_sha256": two["next_batch_sha256"],
    }


def copy_roundtrip(reference: Path, output: Path) -> None:
    """Copy only local native checkpoint generations, pointer and scientific binding."""
    native_checkpoint(reference)
    source = reference / "checkpoints"
    generations = list(source.glob("checkpoint-*"))
    if not 1 <= len(generations) <= MAX_GENERATIONS:
        raise ValueError("Reference checkpoint generation count exceeds its bound")
    output.mkdir(parents=True, exist_ok=False)
    target = output / "checkpoints"
    target.mkdir()
    for generation in generations:
        if generation.is_symlink() or not generation.is_dir():
            raise ValueError("Roundtrip source generation must be a direct directory")
        state_files(generation)
        if (generation / "complete.json").is_symlink():
            raise ValueError("Roundtrip receipt must be a direct local file")
        shutil.copytree(generation, target / generation.name)
    atomic_write_json(target / "latest.json", json.loads((source / "latest.json").read_text()))
    atomic_write_json(
        output / "provenance.json", json.loads((reference / "provenance.json").read_text())
    )


def controls(harness: Harness, reference: Path) -> dict:
    baseline, receipt = native_checkpoint(reference)
    attempts, comparisons = [], {}
    for case in ("repeat_1", "repeat_2", "roundtrip"):
        root = harness.output / case
        root.mkdir()
        child = Harness(
            root,
            harness.config,
            harness.train_path,
            harness.valid_path,
            harness.residues,
            harness.preflight,
            harness.batch_size,
            harness.deadline,
            [],
        )
        if case == "roundtrip":
            copy_roundtrip(reference, root / "baseline")
        record = attempt(child, "baseline", resume=case == "roundtrip")
        attempts.append({"control": case, **record})
        compare_case(child, "baseline", baseline, receipt)
        comparisons[case] = full_checkpoint_comparison(
            reference, root / "baseline", harness.deadline
        )
        atomic_write_json(
            harness.output / "controls_progress.json",
            {"attempts": attempts, "comparisons": comparisons},
        )
    recovery = {}
    for case in ("pause", "signal", "kill"):
        if (reference.parent / case / "training_summary.json").exists():
            recovery[case] = full_checkpoint_comparison(
                reference, reference.parent / case, harness.deadline
            )
    return {
        "schema_version": 1,
        "status": "measured",
        "tolerances_applied": False,
        "tracking": "local_only_untracked",
        "batch_size": harness.batch_size,
        "successful_updates": 6,
        "reference_output": str(reference),
        "configuration_sha256": file_sha256(harness.config),
        "attempts": attempts,
        "uninterrupted_repeatability_exact": all(
            comparisons[key]["exact_equal"] for key in ("repeat_1", "repeat_2")
        ),
        "checkpoint_roundtrip_exact": comparisons["roundtrip"]["exact_equal"],
        "controls": comparisons,
        "recovery": recovery,
    }


def guarded_output(output: Path, reference: Path, train: str, valid: str, residues: Path) -> Path:
    resolved = validate_output_directory(output, train, valid, residues)
    protected = reference.resolve(strict=True).parent
    if resolved.is_relative_to(protected) or protected.is_relative_to(resolved):
        raise ValueError("Controls output overlaps the read-only reference artifact tree")
    return resolved


@app.command()
def main(
    train_path: Annotated[str, typer.Option(...)],
    valid_path: Annotated[str, typer.Option(...)],
    residues_path: Annotated[Path, typer.Option(..., exists=True)],
    preflight_receipt: Annotated[Path, typer.Option(..., exists=True)],
    reference_output: Annotated[Path, typer.Option(..., exists=True, file_okay=False)],
    output_dir: Annotated[Path, typer.Option(...)],
    max_seconds: Annotated[int, typer.Option(min=120, max=650)] = 650,
) -> None:
    verify_snapshot(PACKAGE.parents[1])
    output_dir = guarded_output(output_dir, reference_output, train_path, valid_path, residues_path)
    config = reference_output.parent / "verification_config.yaml"
    original_hash = file_sha256(config)
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    harness = Harness(
        output_dir,
        config,
        train_path,
        valid_path,
        residues_path,
        preflight_receipt,
        128,
        started + max_seconds,
        [],
    )
    try:
        report = controls(harness, reference_output)
        if file_sha256(config) != original_hash:
            raise ValueError("Original verification configuration changed during controls")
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
            "tolerances_applied": False,
        }
    report["wall_seconds"] = time.monotonic() - started
    atomic_write_json(output_dir / "training_controls.json", report)
    print(
        json.dumps(
            {"status": report["status"], "report": str(output_dir / "training_controls.json")}
        )
    )
    raise typer.Exit(0 if report["status"] == "measured" else 1)


if __name__ == "__main__":
    app()
