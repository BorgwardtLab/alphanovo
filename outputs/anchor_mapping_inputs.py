"""Shared immutable input contract for the full AN+ identification cohort."""

import hashlib
import json
from pathlib import Path

from alphanovo.utils import entrapment
from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE as ACCEPTANCE

SCHEMA = "anplus_identification_inputs/v2"
MODEL = "spectrum_constrained_mass_intervals/v1"
SEARCH_ARM = "uhgp90"
SEARCH_ARMS = {"uhgp90", "uhgp90_standard"}
SOURCES = {"catalogue": "background", "appended": "prediction"}


def _validate_population_counts(frozen: dict, samples: list[str]) -> None:
    for source in SOURCES:
        total = sum(frozen["accepted_counts"][frozen["population"]["search_arm"]][sample][source] for sample in samples)
        if total != frozen["population"][f"{source}_psms"]:
            raise ValueError(f"AN+ completion population count mismatch: {source}")


def _validate_population(frozen: dict) -> dict:
    if frozen.get("schema") != SCHEMA or frozen["acceptance"] != ACCEPTANCE:
        raise ValueError("Expected the current explicitly filtered identification population")
    if frozen.get("scientific_model") != MODEL or "original_inputs" not in frozen:
        raise ValueError("Identification manifest lacks scientific model or original input binding")
    population = frozen["population"]
    if (
        population["kind"] != "identifications"
        or population["search_arm"] not in SEARCH_ARMS
        or population["acceptance"] != ACCEPTANCE
    ):
        raise ValueError("Filtered population identity differs")
    for name in ("peptide_count", "accepted_psms", "catalogue_psms", "appended_psms"):
        if type(population[name]) is not int or population[name] < 0:
            raise ValueError("Filtered population census must contain nonnegative integer counts")
    if (
        population["accepted_psms"] != population["catalogue_psms"] + population["appended_psms"]
        or population["peptide_count"] > population["accepted_psms"]
    ):
        raise ValueError("Filtered population source or peptide totals differ")
    if population["search_arm"] == "uhgp90_standard" and population["appended_psms"]:
        raise ValueError("The standard reference search cannot contain appended targets")
    return population


def _original_graph(frozen: dict) -> dict:
    contract = frozen["input_contract"]
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != contract["sha256"]:
        raise ValueError("Identification input contract producer changed after the cohort was frozen")
    identity = frozen["original_inputs"]
    path = Path(identity["path"])
    content = path.read_bytes()
    stat = path.stat()
    if (
        stat.st_size != identity["size"]
        or stat.st_mtime_ns != identity["mtime_ns"]
        or hashlib.sha256(content).hexdigest() != identity["sha256"]
    ):
        raise ValueError("Original immutable input manifest changed")
    original = json.loads(content)
    if original.get("schema") != "metaproteomics_isobaric_taxonomy/v1":
        raise ValueError("Identification cohort must bind the original isobaric input manifest")
    if any(frozen[key] != original[key] for key in ("analysis_identity", "searches", "references")):
        raise ValueError("Identification cohort changed the original completion/reference graph")
    return original


def _validate_search_counts(frozen: dict) -> None:
    if set(frozen["accepted_counts"]) != set(frozen["searches"]):
        raise ValueError("Filtered counts omit an original search condition")
    for arm, searches in frozen["searches"].items():
        if set(frozen["accepted_counts"][arm]) != set(searches):
            raise ValueError(f"Filtered counts omit a source acquisition: {arm}")
        for sample, completion in searches.items():
            counts = frozen["accepted_counts"][arm][sample]
            if set(counts) != set(SOURCES):
                raise ValueError("Filtered target assignment classes differ")
            for source, raw_key in SOURCES.items():
                if (
                    type(counts[source]) is not int
                    or not 0 <= counts[source] <= completion["validated_counts"][raw_key]
                ):
                    raise ValueError("Filtered counts exceed their bound raw accepted population")


def _validate_memberships(frozen: dict, samples: list[str]) -> None:
    if set(frozen["run_memberships"]) != set(samples):
        raise ValueError("Identification membership declarations do not cover the exact cohort")
    for sample in samples:
        memberships = frozen["run_memberships"][sample]
        if set(memberships) != set(SOURCES):
            raise ValueError("Filtered membership assignment classes differ")
        for source in SOURCES:
            declaration = memberships[source]
            expected = frozen["accepted_counts"][frozen["population"]["search_arm"]][sample][source]
            if declaration["accepted"] != expected or not 0 <= declaration["unique_normalized_peptides"] <= expected:
                raise ValueError("Filtered membership count differs from its bound PSM census")


def _validate_probability_filter(frozen: dict) -> None:
    identity = frozen["probability_filter"]
    if (
        Path(identity["path"]).resolve() != Path(entrapment.__file__).resolve()
        or hashlib.sha256(Path(entrapment.__file__).read_bytes()).hexdigest() != identity["sha256"]
    ):
        raise ValueError("The bound reported PSM probability predicate changed")


def load_manifest(path: Path) -> dict:
    """Load a filtered identification census and its immutable original reports.

    Parameters
    ----------
    path : pathlib.Path
        Manifest emitted by the identification census freezer.

    Returns
    -------
    dict
        Validated original completion graph and qualifying membership identities.
    """
    frozen = json.loads(Path(path).read_text())
    population = _validate_population(frozen)
    _original_graph(frozen)
    samples = frozen["analysis_identity"]["cohort"]["samples"]
    if len(samples) != len(set(samples)) or set(samples) != set(frozen["searches"][population["search_arm"]]):
        raise ValueError("Completion cohort differs from the frozen analysis cohort")
    _validate_search_counts(frozen)
    _validate_memberships(frozen, samples)
    _validate_probability_filter(frozen)
    _validate_population_counts(frozen, samples)
    return frozen
