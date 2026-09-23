"""Load explicit native InstaNovo CPU cache profiles and producer records."""

import json
import os
import subprocess
from pathlib import Path

from experiments.benchmark.artifacts import file_identity

ROOT = Path(__file__).resolve().parents[2]
MODULE = "experiments.benchmark.instanovo_knapsack_native"
FILES = ("chart.npy", "masses.npy", "parameters.pkl")
PROFILES = {"InstaNovo": "default", "InstaNovo+": "default", "InstaNovo-P": "instanovo-p"}


def _profile(profile: str) -> None:
    if profile not in set(PROFILES.values()):
        raise ValueError(f"unsupported native knapsack profile: {profile}")


def _snapshot(checkpoint: Path, runtime: Path) -> dict:
    return {
        "checkpoint": file_identity(checkpoint),
        "runtime": str(runtime.resolve(strict=True)),
        "producer_root": str(ROOT),
        "producer": MODULE,
    }


def _read_config(runtime: Path, profile: str) -> dict:
    environment = os.environ | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT)}
    environment.pop("INSTANOVO_KNAPSACK_PATH", None)
    result = subprocess.check_output(  # noqa: S603 - selected native interpreter and fixed module
        [str(runtime / "bin/python"), "-B", "-m", MODULE, "describe", "--profile", profile],
        cwd=ROOT,
        env=environment,
        text=True,
    )
    rows = [
        line.removeprefix("KNAPSACK_CONFIG=") for line in result.splitlines() if line.startswith("KNAPSACK_CONFIG=")
    ]
    if len(rows) != 1:
        raise ValueError("native config probe did not return exactly one configuration")
    return json.loads(rows[0])


def load_cache(manifest: Path, *, checkpoint: Path, profile: str, runtime: Path) -> dict:
    """Load an explicitly selected cache and check its decoder configuration.

    Regenerate into a new destination to refresh a cache. Producer records do not
    authenticate checkpoint, runtime, or cache bytes.
    """
    _profile(profile)
    manifest = manifest.resolve(strict=True)
    identity = file_identity(manifest)
    completed = json.loads(manifest.read_text())
    if completed.get("schema_version") != 1 or completed.get("kind") != "instanovo_native_knapsack":
        raise ValueError("unsupported native cache manifest")
    if completed.get("state") != "complete" or not completed.get("completed_at"):
        raise ValueError("incomplete native cache generation")
    started_path = manifest.parent / "generation.json"
    started = json.loads(started_path.read_text())
    if started.get("schema_version") != 1 or started.get("kind") != "instanovo_native_knapsack_generation":
        raise ValueError("unsupported native cache generation metadata")
    if started.get("profile") != profile:
        raise ValueError("native cache profile does not match the requested decoder")
    if started.get("device") != "cpu" or started.get("routine") != "instanovo.transformer.predict._setup_knapsack":
        raise ValueError("native cache was not produced by the CPU author routine")
    snapshot = started["inputs"]
    if Path(snapshot["checkpoint"]["path"]).resolve() != checkpoint.resolve(strict=True):
        raise ValueError("native cache checkpoint path differs from the selected checkpoint")
    config = _read_config(runtime, profile)
    if started["config"] != config or started["max_isotope_error"] != config.get("max_isotope_error", 1):
        raise ValueError("native cache configuration differs from the author decoder")
    directory = manifest.parent / "knapsack"
    if started["outputs"] != [str(directory / name) for name in FILES]:
        raise ValueError("native cache outputs differ from the pre-generation declaration")
    if completed["knapsack_path"] != str(directory) or {path.name for path in directory.iterdir()} != set(FILES):
        raise ValueError("native cache file set or location changed")
    return {
        "manifest": identity,
        "knapsack_path": str(directory),
        "checkpoint": snapshot["checkpoint"],
        "profile": profile,
        "max_isotope_error": started["max_isotope_error"],
        "inputs": [str(manifest), str(started_path), *(row["path"] for row in completed["files"])],
    }
