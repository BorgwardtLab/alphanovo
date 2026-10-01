"""Shared completion-proof and interrupted-workspace guards for reinjection stages."""

import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from alphanovo.tokenizers import tokenizers
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_screen, reinjection_spectra
from experiments.metaproteomics_explorations.validation import require as _require


def validate_frozen_producers(root: Path, frozen: dict) -> None:
    """Accept changed shared modules only through explicit input-bound equivalence evidence.

    The original producer identities remain historical execution facts. A later
    source edit is neither an automatic invalidation of immutable inputs nor
    permission to skip provenance checks.
    """
    current = [dda._file_identity(Path(item["path"])) for item in frozen["producers"]]
    if current == frozen["producers"]:
        return
    path = root / "provenance" / "PREFLIGHT_EQUIVALENCE.json"
    _require(bool(path.is_file()), "Changed preflight producers require explicit current equivalence evidence")
    proof = json.loads(path.read_text())
    _require(
        proof["status"] == "complete"
        and proof["preflight"] == dda._file_identity(root / "preflight" / "COMPLETE.json")
        and (proof["historical_producers"] == frozen["producers"])
        and (proof["current_producers"] == current)
        and (proof["settings"] == frozen["settings"]),
        "Preflight producer equivalence is incomplete or belongs to different inputs",
    )
    for field in ("runs", "folds", "references", "basis", "analysis_runs"):
        if proof["inputs"][field] != frozen[field]:
            raise ValueError(f"Preflight equivalence changed frozen {field}")
    comparison = proof["comparison"]
    _require(
        comparison["passed"] is True
        and (not comparison["cases"] < 1)
        and (comparison["selection_equal"] is True)
        and (comparison["acceptance_equal"] is True)
        and (comparison["workflow_equal"] is True),
        "Current selection, acceptance and search settings were not proven equivalent",
    )
    _require(
        proof["evidence"] and proof["execution_producers"],
        "Preflight equivalence has no bound execution evidence",
    )
    for item in [*current, *proof["execution_producers"], *proof["evidence"].values()]:
        dda._validate_file_identity(item, "current preflight equivalence evidence")


def validate_screen_proof(root: Path) -> dict:
    """Require successful scientific evidence bound to every current scientific producer."""
    path = root / "provenance" / "SCREEN_VALIDATION.json"
    proof = json.loads(path.read_text())
    _require(proof["status"] == "complete" and proof["producers"], "Screen scientific validation is not complete")
    required = (
        set(reinjection_screen.scientific_producer_paths())
        | set(raw_cache.scientific_producer_paths())
        | {
            str(Path(reinjection_spectra.__file__).resolve()),
            str(Path(tokenizers.__file__).resolve()),
            str(Path(__file__).with_name("reinjection_screen_workflow.py").resolve()),
            str(Path(__file__).with_name("reinjection_index.py").resolve()),
            str(Path(__file__).with_name("reinjection_catalog.py").resolve()),
            str(Path(__file__).with_name("reinjection_cohort.py").resolve()),
            str(Path(__file__).with_name("reinjection_search_space.py").resolve()),
            str(Path(__file__).with_name("NativeSearchSpace.java").resolve()),
            str(Path(__file__).resolve()),
        }
    )
    _require(
        bool(required.issubset({item["path"] for item in proof["producers"]})),
        "Scientific validation omits required current package or screening producers",
    )
    _require(
        isinstance(proof["package_boundary"], dict) and proof["package_boundary"],
        "Missing package scientific behavior boundary",
    )
    for item in proof["producers"]:
        dda._validate_file_identity(item, "screen scientific producer")
    dda._validate_file_identity(proof["scientific_definitions"], "generated scientific definitions")
    definitions = json.loads(Path(proof["scientific_definitions"]["path"]).read_text())
    _require(
        definitions == reinjection_screen.current_scientific_definitions(),
        "Current package numerical chemistry differs from validated definitions",
    )
    for field in ("native_digest", "native_digest_export"):
        if field not in proof:
            raise ValueError(f"Scientific validation omits required native digestion evidence: {field}")
        dda._validate_file_identity(proof[field], "native digestion validation evidence")
    native_digest = json.loads(Path(proof["native_digest"]["path"]).read_text())
    reinjection_screen.validate_native_digest(native_digest, reinjection_screen.ScreenSettings())
    exported = json.loads(Path(proof["native_digest_export"]["path"]).read_text())
    producer = dda._file_identity(Path(__file__).with_name("NativeSearchSpace.java"))
    _require(
        exported["status"] == "complete"
        and exported["output"] == proof["native_digest"]
        and (exported["inputs_before"] == native_digest["origin"])
        and (exported["inputs_after"] == native_digest["origin"])
        and (native_digest["origin"]["producer"] == producer)
        and (not set(exported["only_computational_parameter_changes"]) - {"database_name", "num_threads"}),
        "Native digestion export is incomplete, stale or changed scientific search parameters",
    )
    for item in [*native_digest["origin"].values(), exported["actual_search_parameters"]]:
        dda._validate_file_identity(item, "native digestion export input")
    for field in ("direct_comparison", "exhaustive_small_cases"):
        if proof[field]["passed"] is not True or proof[field]["cases"] <= 0:
            raise ValueError(f"Missing successful scientific validation: {field}")
    _require(
        proof["exhaustive_small_cases"]["domain_exhausted"] is True,
        "Finite exhaustive oracle was not exhausted",
    )
    resource = proof["resource_probe"]
    _require(
        resource["passed"] is True and (not resource["elapsed_seconds"] <= 0) and (not resource["peak_rss_kib"] <= 0),
        "Missing successful real-input resource probe",
    )
    _require(bool(proof.get("evidence")), "Scientific validation has no bound execution evidence")
    for item in proof["evidence"].values():
        dda._validate_file_identity(item, "screen validation execution evidence")
    return dda._file_identity(path)


def start_workspace(stage: Path, root: Path, binding: dict, *, resume: bool = False) -> None:
    """Restart only provenance-compatible incomplete work, retaining every prior byte.

    The archive is failed execution evidence, not another scientific output generation.
    Nothing from an interrupted attempt is accepted as a completed checkpoint.
    """
    stage = stage.resolve()
    root = root.resolve()
    relative = stage.relative_to(root)
    if stage.exists():
        if not resume:
            raise FileExistsError(f"{stage}: use --resume for binding-checked interrupted work")
        _require(not (stage / "COMPLETE.json").exists(), "Refuse to restart or overwrite a completed scientific stage")
        marker = next(
            (stage / name for name in ("STARTED.json", "PARTIAL.json", "SUBMITTED.json") if (stage / name).is_file()),
            None,
        )
        _require(marker is not None, "Interrupted directory has no binding proof; refusing guessed reuse")
        previous = json.loads(marker.read_text())
        _require(previous["binding"] == binding, "Interrupted stage binding differs; refusing incompatible resume")
        for execution_file in ("STARTED.json", "LAUNCH.json", "SUBMITTED.json"):
            if not (stage / execution_file).is_file():
                continue
            execution = json.loads((stage / execution_file).read_text())
            job_id = execution.get("slurm_job_id") or execution.get("job_id")
            if job_id:
                result = subprocess.run(  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
                    ["sacct", "-X", "-n", "-j", str(job_id), "--format=State%30", "--parsable2"],  # noqa: S607 -- cluster SLURM tools resolve from PATH
                    check=True,
                    capture_output=True,
                    text=True,
                )
                states = {line.split("|")[0].strip().split()[0] for line in result.stdout.splitlines() if line.strip()}
                terminal = {
                    "COMPLETED",
                    "FAILED",
                    "CANCELLED",
                    "TIMEOUT",
                    "OUT_OF_MEMORY",
                    "NODE_FAIL",
                    "PREEMPTED",
                    "BOOT_FAIL",
                    "DEADLINE",
                    "REVOKED",
                }
                if not states or not states.issubset(terminal):
                    raise ValueError(f"Refuse to restart a live or unknown SLURM execution: {job_id}")
        archive = root / "interrupted" / relative / uuid4().hex
        archive.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(archive)
    stage.mkdir(parents=True)
    dda._write_json_atomic(stage / "STARTED.json", {"binding": binding, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
