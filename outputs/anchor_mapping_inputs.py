"""Shared immutable input contract for the full AN+ identification cohort."""

import hashlib
import json
from pathlib import Path

SCHEMA = "anplus_identification_inputs/v1"
MODEL = "spectrum_constrained_mass_intervals/v1"
SEARCH_ARM = "uhgp90"
SOURCES = {"catalogue": "background", "appended": "prediction"}
POPULATION = {
    "kind": "anplus_identifications",
    "search_arm": SEARCH_ARM,
    "peptide_count": 403725,
    "accepted_psms": 3249001,
    "catalogue_psms": 2499320,
    "appended_psms": 749681,
}


def _validate_population_counts(frozen: dict, samples: list[str]) -> None:
    for source, key in SOURCES.items():
        total = sum(frozen["searches"][SEARCH_ARM][sample]["validated_counts"][key] for sample in samples)
        if total != POPULATION[f"{source}_psms"]:
            raise ValueError(f"AN+ completion population count mismatch: {source}")


def load_manifest(path: Path) -> dict:
    """Load and validate a frozen AN+ identification input graph.

    Parameters
    ----------
    path : pathlib.Path
        Manifest emitted by the AN+ census freezer.

    Returns
    -------
    dict
        Validated original completion graph and AN+ membership identities.
    """
    frozen = json.loads(Path(path).read_text())
    if frozen.get("schema") != SCHEMA or frozen.get("population") != POPULATION:
        raise ValueError("Expected the explicitly frozen full AN+ identification population")
    if frozen.get("scientific_model") != MODEL or "original_inputs" not in frozen:
        raise ValueError("AN+ manifest lacks scientific model or original input binding")
    contract = frozen["input_contract"]
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != contract["sha256"]:
        raise ValueError("AN+ input contract producer changed after the cohort was frozen")
    original_identity = frozen["original_inputs"]
    original_path = Path(original_identity["path"])
    original_bytes = original_path.read_bytes()
    stat = original_path.stat()
    if (
        stat.st_size != original_identity["size"]
        or stat.st_mtime_ns != original_identity["mtime_ns"]
        or hashlib.sha256(original_bytes).hexdigest() != original_identity["sha256"]
    ):
        raise ValueError("Original immutable input manifest changed")
    original = json.loads(original_bytes)
    if original.get("schema") != "metaproteomics_isobaric_taxonomy/v1":
        raise ValueError("AN+ cohort must bind the original isobaric input manifest")
    if any(frozen[key] != original[key] for key in ("analysis_identity", "searches", "references")):
        raise ValueError("AN+ cohort changed the original completion/reference graph")
    samples = frozen["analysis_identity"]["cohort"]["samples"]
    if len(samples) != len(set(samples)) or set(samples) != set(frozen["searches"][SEARCH_ARM]):
        raise ValueError("AN+ completion cohort differs from the frozen analysis cohort")
    if set(frozen["run_memberships"]) != set(samples):
        raise ValueError("AN+ membership declarations do not cover the exact cohort")
    _validate_population_counts(frozen, samples)
    return frozen
