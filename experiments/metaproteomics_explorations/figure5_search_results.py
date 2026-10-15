"""Reduce intact searches and explicitly refresh bound historical Figure 5 reports."""

import copy
import hashlib
import json
import math
import multiprocessing
import os
import re
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, BinaryIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.cli import dda_search
from alphanovo.utils import entrapment, mass_equivalent, peptides
from alphanovo.utils.entrapment import ACCEPT_PROBABILITY, passes_percolator_probability
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import reinjection_discovery_comparison as comparison
from experiments.metaproteomics_explorations import reinjection_results as reports
from experiments.metaproteomics_explorations import reinjection_screen as screening
from experiments.metaproteomics_explorations import reinjection_search_space as search_space
from scripts.dda_search import fragpipe, native_hits, peptide_inputs, protein_assignments

app = typer.Typer(add_completion=False, no_args_is_help=True)
REPORT_SCHEMA = "figure5_intact_report/v1"
RESULTS_SCHEMA = "figure5_intact_results/v1"
REFRESH_SCHEMA = "fig5_report_refresh_preparation/v1"
REFRESH_EXECUTION = "bound_report_probability_refresh"
REFRESH_RECEIPTS = (
    "prepared",
    "search_complete",
    "matched_complete",
    "native_parameters",
    "assignment_proof",
    "assignment_inventory",
)
BATCH_ROWS = 10_000
GROUP_BATCH = 1_000
SOURCE_FLAGS = ("reference_assignment", "appended_assignment", "unresolved_assignment")
PRIMARY_FLAGS = ("primary_reference_assignment", "primary_appended_assignment", "primary_unresolved_assignment")
EXPECTED_SEARCHES = (
    "pooled_standard",
    "pooled_augmented",
    *(f"crossfit_{fold}_{arm}" for fold in "ABC" for arm in ("standard", "augmented")),
    *(f"all12_{fold}" for fold in "ABC"),
)
SCOPED_OUTPUTS = {
    "reinjection": frozenset(
        {
            "reinjection_membership",
            "sequence_groups",
            "reinjection_source_groups",
            "reinjection_yields",
            "reinjection_yields_table",
            "identification_yields",
            "reinjection_observations",
        }
    ),
    "pooled": frozenset(
        {
            "pooled_endpoints",
            "pooled_sequence_groups",
            "pooled_observations",
            "pooled_assignments",
            "pooled_peptide_reports",
            "pooled_cohort",
            "pooled_membership",
        }
    ),
}
REUSE_PRODUCER_INPUTS = frozenset(
    {
        "producer",
        "fragpipe_runtime_source",
        "protein_assignment_source",
        "assignment_files_producer",
        "file_relations_producer",
        "peptide_input_source",
        "adapter_source",
        "adapter_entrypoint_source",
    }
)
POLICY = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 before counting or peptide deduplication",
    "probability_population": "every target search arm before peptide deduplication",
    "reinjection_acceptance": reports.JOIN_POLICY,
    "reinjection_sources": reports.SOURCE_POLICY,
    "pooled_acceptance": "target PSM membership with reported Probability >= 0.99; the independently filtered peptide-report endpoint requires qualifying target PSM support, while pooled PSM acceptance retains its existing report rules",
    "pooled_main_b": "qualifying target PSM counts and independently filtered peptide-report mass groups with qualifying PSM support; primary source flags",
    "pooled_main_c_f": "PSM-derived I/L-normalized sequences; any valid appended primary assignment across runs takes precedence",
    "intact_audit": "reported AN accession requires a whole I/L-normalized parent and an offered localized form; rejected assignments stay audited and do not remove accepted observations",
    "peptide_form_audit": "peptide/ion Assigned Modifications can aggregate distinct forms; peptide identities require qualifying target PSM support, while source localizations use qualifying PSM forms or the accepted ion's representative Modified Sequence within independently filtered peptide membership",
    "mass_groups": "connected components over observed normalized sequences only; symmetric unmodified single/di-residue swaps; exclude directional D->N and E->Q",
    "mass_group_an_only": "any reference or unresolved member excludes that population's entire group from AN-only",
    "qualification": "historical retained candidates and screening qualification are reused; no reference-absence assessment is recertified",
}
OBS_SCHEMA = pa.schema(
    [
        *[(name, pa.string()) for name in ("observation_id", "search_name", "fold", "condition", "arm", "run")],
        ("scan", pa.int64()),
        ("charge", pa.int64()),
        *[
            (name, pa.string())
            for name in ("spectrum", "sequence", "normalized_sequence", "modified_form", "assigned_modifications")
        ],
        *[(name, pa.float64()) for name in ("calculated_mass", "observed_mass", "precursor_mz", "retention")],
        ("protein_start", pa.string()),
        ("primary_protein", pa.string()),
        ("psm_report_row", pa.int64()),
        *[
            (name, pa.bool_())
            for name in (
                "target",
                "accepted",
                "peptide_report_member",
                "ion_report_member",
                *SOURCE_FLAGS,
                *PRIMARY_FLAGS,
            )
        ],
        *[
            (name, pa.string())
            for name in (
                "protein_ids",
                "appended_protein_ids",
                "rejected_appended_protein_ids",
                "unresolved_protein_ids",
            )
        ],
        ("mapped_proteins_complete", pa.bool_()),
        ("psm_raw", pa.string()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        *[
            (name, pa.string())
            for name in (
                "search_name",
                "condition",
                "arm",
                "sequence",
                "normalized_sequence",
                "assigned_modifications",
                "primary_protein",
            )
        ],
        ("report_row", pa.int64()),
        *[(name, pa.bool_()) for name in (*SOURCE_FLAGS, *PRIMARY_FLAGS)],
        *[
            (name, pa.string())
            for name in (
                "protein_ids",
                "appended_protein_ids",
                "rejected_appended_protein_ids",
                "unresolved_protein_ids",
                "source_audit_basis",
                "supported_constituent_forms",
            )
        ],
        ("report_raw", pa.string()),
    ]
)
ASSIGN_SCHEMA = pa.schema(
    [
        *[(name, pa.string()) for name in ("observation_id", "normalized_sequence", "arm", "primary_protein")],
        *[
            (name, pa.list_(pa.string()))
            for name in ("protein_ids", "appended_proteins", "rejected_appended_proteins", "unresolved_proteins")
        ],
    ]
)
WORKER_INDEX: dict[str, int] = {}
WORKER_RULES: dict[str, tuple[str, ...]] = {}


@dataclass(frozen=True)
class SearchInputs:
    """Validated search ownership and artifacts consumed by a report stage."""

    row: dict
    stage: Path
    preparation: dict
    completed: dict
    matched: dict
    bindings: dict
    reports: dict[str, dict]
    settings: screening.ScreenSettings


@dataclass
class _JoinChecks:
    identities: dict[Path, dict]
    digests: set[Path] = field(default_factory=set)

    def validate(self, identity: dict, label: str, *, digest: bool = True) -> Path:
        path = Path(identity["path"])
        if path in self.identities and self.identities[path] != identity:
            raise ValueError(f"Joined inputs declare conflicting identities: {label}")
        if digest and path not in self.digests:
            _validated(identity, label)
            self.digests.add(path)
        self.identities[path] = dict(identity)
        state = path.stat()
        if (state.st_size, state.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
            raise ValueError(f"Joined input changed after validation: {label}")
        return path


@dataclass(frozen=True)
class _JoinedScope:
    identity: dict
    completed: dict
    prepared: dict


def _load(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON mapping: {path}")
    return value


def _record(path: Path, value: dict) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _validated(identity: dict, label: str) -> Path:
    peptide_inputs.validate_file_identity(identity, label)
    return Path(identity["path"])


def _content_equal(first: dict, second: dict) -> bool:
    return all(first[key] == second[key] for key in ("sha256", "size"))


def _ownership(name: str) -> tuple[str, str, str]:
    if name not in EXPECTED_SEARCHES:
        raise ValueError(f"Unknown Figure 5 search: {name}")
    if name.startswith("pooled_"):
        arm = name.removeprefix("pooled_")
        return "pooled", name, arm
    if name.startswith("all12_"):
        return name[-1], "all_injection_discovery", "augmented"
    _, fold, arm = name.split("_")
    return fold, "baseline" if arm == "standard" else "heldout_augmented", arm


def _native_settings(original: Path, executed: Path) -> dict:
    first, second = (peptide_inputs._parameters(path) for path in (original, executed))
    for values in (first, second):
        values.pop("database_name")
        values.pop("num_threads")
    if first != second:
        raise ValueError("Completed search changed frozen native scientific settings")
    expected = {"variable_mod_01": "15.9949 M 3", "variable_mod_02": "42.0106 [^ 1", "add_C_cysteine": "57.02146"}
    if any(second[key] != value for key, value in expected.items()):
        raise ValueError("Report source translator requires the frozen Figure 5 chemistry")
    return second


def _screen_settings(native: dict) -> screening.ScreenSettings:
    lower, upper = map(float, native["digest_mass_range"].split())
    charges = list(map(int, native["precursor_charge"].split()))
    isotopes = list(map(int, native["isotope_error"].split("/")))
    return screening.ScreenSettings(
        precursor_ppm=float(native["precursor_true_tolerance"]),
        fragment_ppm=float(native["fragment_mass_tolerance"]),
        isotope_min=min(isotopes),
        isotope_max=max(isotopes),
        min_length=int(native["digest_min_length"]),
        max_length=int(native["digest_max_length"]),
        min_mass=lower,
        max_mass=upper,
        missed_cleavages=int(native["allowed_missed_cleavage_1"]),
        max_variable_mods=int(native["max_variable_mods_per_peptide"]),
        enzyme_rule="Trypsin/P",
        min_charge=charges[0],
        max_charge=charges[1],
    )


def _report_paths(stage: Path) -> dict[str, dict]:
    result = {}
    for label in ("psm", "ion", "peptide"):
        paths = sorted(stage.rglob(f"{label}.tsv"))
        if len(paths) != 1:
            raise ValueError(f"Completed Figure 5 batch requires exactly one {label}.tsv: {stage}")
        result[label] = peptide_inputs.file_identity(paths[0])
    return result


def _reused_native_hits(completed: dict) -> bool:
    if "execution" not in completed:
        return False
    if completed["schema"] != native_hits.SCHEMA or completed["execution"] != native_hits.EXECUTION:
        raise ValueError("Completed search declares an unsupported execution mode")
    if completed["scoring_recomputed"] is not False or completed["rows_dropped"] != 0:
        raise ValueError("Native-hit reuse does not certify unchanged scoring and complete row coverage")
    return True


def _validate_search_records(run_root: Path, name: str) -> SearchInputs:
    prepared_path = run_root / "PREPARED.json"
    prepared = _load(prepared_path)
    if prepared["status"] != "complete" or prepared["schema"] != "fig5_intact_search_preparation/v1":
        raise ValueError("Intact search preparation is incomplete or has another schema")
    rows = [row for row in prepared["searches"] if row["name"] == name]
    if len(rows) != 1:
        raise ValueError("Search ownership is absent or repeated in PREPARED.json")
    row = rows[0]
    config = OmegaConf.load(_validated(row["config"], "frozen Figure 5 configuration"))
    stage = Path(config.paths.output_dir).resolve()
    if stage != run_root / "searches" / name:
        raise ValueError("Prepared search points outside its owned generation workspace")
    complete_path, matched_path = stage / "COMPLETE.json", stage / "MATCHED_COMPLETE.json"
    completed, matched = _load(complete_path), _load(matched_path)
    if completed["status"] != "complete" or matched["status"] != "complete":
        raise ValueError("Actual native search or matched-settings certification is incomplete")
    if matched["name"] != name or matched["runs"] != row["runs"]:
        raise ValueError("Matched search certificate belongs to another population")
    preparation = peptide_inputs.file_identity(prepared_path)
    if matched["preparation"] != preparation or matched["search"] != peptide_inputs.file_identity(complete_path):
        raise ValueError("Matched search certificate binds different preparation or execution")
    if completed["inputs"] != row["frozen_inputs"]:
        raise ValueError("Actual search inputs differ from frozen prepared inputs")
    native = _validate_native_certificate(stage, row, completed, matched)
    bindings = {
        "prepared": preparation,
        "search_complete": matched["search"],
        "matched_complete": peptide_inputs.file_identity(matched_path),
        "config": row["config"],
        "native_parameters": completed["outputs"]["parameters"],
        "original_parameters": row["native_parameters"],
        "source_database": row["database"],
        "searched_adapter": completed["outputs"]["adapter"],
        "inventory_java": completed["inputs"]["java"],
    }
    bindings.update(_launch_bindings(stage, completed, matched, prepared))
    report_files = _report_paths(stage)
    if _reused_native_hits(completed):
        expected = {str(Path(identity["path"]).relative_to(stage)): identity for identity in report_files.values()}
        if completed["reports"] != expected:
            raise ValueError("Native-hit reuse completion binds different confidence reports")
    return SearchInputs(row, stage, preparation, completed, matched, bindings, report_files, _screen_settings(native))


def _launch_bindings(stage: Path, completed: dict, matched: dict, prepared: dict) -> dict:
    launch = _load(stage / "LAUNCH.json")
    if launch["inputs"] != completed["inputs"] or launch["command"] != completed["command"]:
        raise ValueError("Completed search differs from its actual launch record")
    reused = _reused_native_hits(completed)
    manifest = launch["outputs"]["search_manifest"] if reused else launch["search_manifest"]
    if manifest != completed["outputs"]["search_manifest"]:
        raise ValueError("Launch and completion bind different actual acquisition manifests")
    if reused:
        _validate_reuse_launch(stage, launch, completed)
    if matched["qualification"] != prepared["qualification"]:
        raise ValueError("Matched search changed the frozen screening qualification")
    profile = _load(_validated(matched["full_shard_profile"], "full-shard native resource qualification"))
    if profile["status"] != "complete" or profile["production_memory_gate_passed"] is not True:
        raise ValueError("Native full-shard resource qualification did not complete")
    bindings = {
        "launch": peptide_inputs.file_identity(stage / "LAUNCH.json"),
        "full_shard_profile": matched["full_shard_profile"],
    }
    if reused:
        bindings.update(
            {
                name: completed["inputs"][name]
                for name in ("original_complete", "original_launch", "original_index_proofs")
            }
        )
        bindings.update(
            {
                name: completed["outputs"][name]
                for name in ("native_hit_reuse", "assignment_proof", "assignment_inventory")
            }
        )
    return bindings


def _validate_reuse_launch(stage: Path, launch: dict, completed: dict) -> None:
    if launch["schema"] != native_hits.SCHEMA or launch["execution"] != native_hits.EXECUTION:
        raise ValueError("Native-hit reuse launch declares another execution mode")
    if completed["outputs"]["launch"] != peptide_inputs.file_identity(stage / "LAUNCH.json"):
        raise ValueError("Native-hit reuse completion binds a different launch")
    if launch["outputs"] != {key: value for key, value in completed["outputs"].items() if key != "launch"}:
        raise ValueError("Native-hit reuse launch and completion outputs disagree")
    if (
        launch["execution_inputs"] != completed["execution_inputs"]
        or launch["execution_inputs_retained"] != completed["execution_inputs_retained"]
    ):
        raise ValueError("Native-hit reuse launch and completion acquisition populations disagree")
    command = launch["command"]
    expected_paths = {
        "--workflow": completed["outputs"]["workflow"]["path"],
        "--manifest": completed["outputs"]["search_manifest"]["path"],
        "--workdir": str(stage),
    }
    for flag, expected in expected_paths.items():
        if command.count(flag) != 1 or str(Path(command[command.index(flag) + 1]).resolve()) != expected:
            raise ValueError(f"Native-hit reuse command did not select its certified {flag}")
    if str(Path(command[0]).resolve()) != completed["inputs"]["fragpipe"]["path"]:
        raise ValueError("Native-hit reuse command selected another FragPipe executable")
    if command.count("--config-tools-folder") != 1:
        raise ValueError("Native-hit reuse command did not select a private tools view")
    tools = Path(command[command.index("--config-tools-folder") + 1]).resolve()
    if not tools.is_relative_to(stage) or (tools / "MSFragger-4.1.jar").resolve(strict=True) != Path(
        completed["outputs"]["adapter"]["path"]
    ):
        raise ValueError("Native-hit reuse command selected another offered-form adapter")


def _validate_native_certificate(stage: Path, row: dict, completed: dict, matched: dict) -> dict:
    settings = matched["matched_native_settings"]
    if settings["original"] != row["native_parameters"] or settings["executed"] != completed["outputs"]["parameters"]:
        raise ValueError("Matched certificate names another native parameter definition")
    if settings["equal_except"] != ["database_name", "num_threads"]:
        raise ValueError("Matched certificate allows other scientific changes")
    original = _validated(settings["original"], "original native settings")
    executed = _validated(settings["executed"], "executed native settings")
    native = _native_settings(original, executed)
    for label, identity in completed["outputs"].items():
        _validated(identity, f"completed search {label}")
    if completed["inputs"]["target_decoy_fasta"] != row["database"]:
        raise ValueError("Actual search used another frozen target/decoy database")
    if _reused_native_hits(completed):
        _validate_reuse_certificate(stage, row, completed)
    else:
        _validate_searched_index(stage, row, completed, executed)
    _validate_inventory_producers(completed)
    return native


def _validate_searched_index(stage: Path, row: dict, completed: dict, executed: Path) -> None:
    workflow = dda_search._workflow_fields(Path(completed["outputs"]["workflow"]["path"]))[1]
    expected = dict(row["settings"])
    expected["database.db-path"] = completed["outputs"]["search_database"]["path"]
    if workflow != expected:
        raise ValueError("Executed workflow changed frozen chemistry, rescoring or acceptance")
    peptide_inputs.validate_index_proof_manifest(
        stage,
        completed["command"],
        executed,
        completed["outputs"]["search_database"],
        int(workflow["msfragger.misc.slice-db"]),
    )


def _validate_inventory_producers(completed: dict) -> None:
    for label, path in (
        ("adapter_source", peptide_inputs.ADAPTER_SOURCE),
        ("adapter_entrypoint_source", peptide_inputs.FRAGPIPE_ENTRYPOINT),
        ("peptide_input_source", Path(peptide_inputs.__file__)),
    ):
        if not _content_equal(peptide_inputs.file_identity(path), completed["inputs"][label]):
            raise ValueError("Report inventory producer differs from the searched adapter definition")


def _validate_reuse_certificate(stage: Path, row: dict, completed: dict) -> None:
    reuse = _load(Path(completed["outputs"]["native_hit_reuse"]["path"]))
    if (
        reuse["schema"] != native_hits.SCHEMA
        or reuse["execution"] != native_hits.EXECUTION
        or reuse["status"] != "prepared"
    ):
        raise ValueError("Native-hit reuse preparation proof is incomplete or has another schema")
    if (
        reuse["scoring_recomputed"] is not False
        or reuse["scientific_workflow_unchanged"] is not True
        or reuse["rows_dropped"] != 0
    ):
        raise ValueError("Native-hit reuse preparation changed scoring or dropped rows")
    expected_outputs = {
        key: value for key, value in completed["outputs"].items() if key not in {"native_hit_reuse", "launch"}
    }
    if reuse["outputs"] != expected_outputs or reuse["execution_changes"] != completed["execution_changes"]:
        raise ValueError("Native-hit reuse preparation and completion disagree")
    original = _validate_reuse_original(completed, reuse)
    _validate_reuse_workflow(stage, row, completed, reuse, original)
    _validate_reuse_producers(completed, reuse)
    audit = _load(Path(completed["outputs"]["assignment_proof"]["path"]))
    _validate_reuse_assignment_inputs(completed, audit)
    _validate_reuse_population(stage, row, completed, reuse, audit)


def _validate_reuse_original(completed: dict, reuse: dict) -> dict:
    names = ("original_complete", "original_launch", "original_index_proofs")
    if reuse["inputs"] != {name: completed["inputs"][name] for name in names}:
        raise ValueError("Native-hit reuse preparation names another original scoring population")
    paths = {name: _validated(completed["inputs"][name], f"reused native {name}") for name in names}
    original, launch = _load(paths["original_complete"]), _load(paths["original_launch"])
    original_stage = paths["original_complete"].parent
    if original["status"] != "complete" or "execution" in original:
        raise ValueError("Reused scoring does not belong to an original completed native search")
    if (
        paths["original_launch"] != original_stage / "LAUNCH.json"
        or paths["original_index_proofs"] != original_stage / "intact_index_proofs.json"
    ):
        raise ValueError("Native-hit reuse mixes original search workspaces")
    if launch["inputs"] != original["inputs"] or launch["command"] != original["command"]:
        raise ValueError("Original native scoring differs from its launch record")
    if reuse["original_search_inputs"] != original["inputs"] or reuse["original_search_outputs"] != original["outputs"]:
        raise ValueError("Native-hit reuse changed original native scoring bindings")
    if any(
        completed["inputs"][key] != value for key, value in original["inputs"].items() if key not in reuse["producers"]
    ):
        raise ValueError("Native-hit reuse changed original scientific input ownership")
    if completed["outputs"]["search_database"] != original["outputs"]["search_database"]:
        raise ValueError("Native-hit reuse changed the original encoded search database")
    if completed["inputs"]["original_index_proofs"] != original["outputs"]["intact_index_proofs"]:
        raise ValueError("Native-hit reuse binds another original native index certificate")
    native_hits._validate_original_outputs(original_stage, original)
    _native_settings(Path(original["outputs"]["parameters"]["path"]), Path(completed["outputs"]["parameters"]["path"]))
    return original


def _validate_reuse_workflow(stage: Path, row: dict, completed: dict, reuse: dict, original: dict) -> None:
    _, workflow = dda_search._workflow_fields(Path(completed["outputs"]["workflow"]["path"]))
    expected = dict(row["settings"])
    if expected["msfragger.run-msfragger"] != "true":
        raise ValueError("Frozen scientific workflow did not define the original native search")
    database = stage / "database/target_decoy.faa"
    if database.resolve(strict=True) != Path(completed["outputs"]["search_database"]["path"]):
        raise ValueError("Native-hit reuse private database alias changed")
    expected.update({"database.db-path": str(database), "msfragger.run-msfragger": "false"})
    allowed = {"database.db-path", "msfragger.run-msfragger"}
    if "msfragger.num_threads" in expected:
        expected["msfragger.num_threads"] = peptide_inputs._parameters(
            Path(completed["outputs"]["parameters"]["path"])
        )["num_threads"]
        allowed.add("msfragger.num_threads")
    if workflow != expected:
        raise ValueError("Native-hit reuse workflow changed frozen chemistry, rescoring or acceptance")
    changes = reuse["execution_changes"]
    expected_changes = {key: {"before": row["settings"][key], "after": workflow[key]} for key in allowed}
    if changes["workflow"] != expected_changes:
        raise ValueError("Native-hit reuse workflow execution differences are not fully certified")
    before = peptide_inputs._parameters(Path(original["outputs"]["parameters"]["path"]))
    after = peptide_inputs._parameters(Path(completed["outputs"]["parameters"]["path"]))
    expected_parameters = {
        key: {"before": before[key], "after": after[key]} for key in ("database_name", "num_threads")
    }
    if changes["parameters"] != expected_parameters or Path(after["database_name"]) != database:
        raise ValueError("Native-hit reuse parameter execution differences are not fully certified")


def _validate_reuse_producers(completed: dict, reuse: dict) -> None:
    paths = {
        "producer": Path(native_hits.__file__),
        "fragpipe_runtime_source": Path(fragpipe.__file__),
        "protein_assignment_source": Path(protein_assignments.__file__),
        "assignment_files_producer": Path(protein_assignments.assignment_files.__file__),
        "file_relations_producer": Path(protein_assignments.relations.__file__),
        "peptide_input_source": Path(peptide_inputs.__file__),
        "adapter_source": peptide_inputs.ADAPTER_SOURCE,
        "adapter_entrypoint_source": peptide_inputs.FRAGPIPE_ENTRYPOINT,
    }
    if set(reuse["producers"]) != set(paths):
        raise ValueError("Native-hit reuse lacks its complete producer closure")
    for label, path in paths.items():
        if reuse["producers"][label] != completed["inputs"][label] or not _content_equal(
            peptide_inputs.file_identity(path), completed["inputs"][label]
        ):
            raise ValueError(f"Report validation differs from the native-hit reuse {label} definition")


def _validate_reuse_assignment_inputs(completed: dict, audit: dict) -> None:
    if audit["schema"] != "dda_native_assignments/v1" or audit["status"] != "complete" or audit["rows_dropped"] != 0:
        raise ValueError("Native assignments lack complete correction with zero dropped rows")
    expected = {
        "parameters": completed["outputs"]["parameters"],
        "adapter": completed["outputs"]["adapter"],
        "database": completed["outputs"]["search_database"],
        "producer": completed["inputs"]["protein_assignment_source"],
        "peptide_inputs_producer": completed["inputs"]["peptide_input_source"],
        "assignment_files_producer": completed["inputs"]["assignment_files_producer"],
        "file_relations_producer": completed["inputs"]["file_relations_producer"],
        "java": completed["inputs"]["java"],
    }
    if (
        audit["inputs"] != expected
        or audit["inventory"]["offered_forms"] != completed["outputs"]["assignment_inventory"]
    ):
        raise ValueError("Native assignment proof used another scorer domain or offered-form inventory")


def _validate_reuse_population(stage: Path, row: dict, completed: dict, reuse: dict, audit: dict) -> None:
    census = completed["native_hit_population"]
    runs = row["run_stems"]
    if row["runs"] < 1 or len(runs) != row["runs"] or len(set(runs)) != len(runs):
        raise ValueError("Prepared native-hit reuse acquisition census is inconsistent")
    if reuse["native_hit_population"] != census or reuse["acquisition_count"] != len(runs):
        raise ValueError("Native-hit reuse preparation names another raw-hit population")
    if [record["run"] for record in census] != runs or [record["run"] for record in audit["files"]] != runs:
        raise ValueError("Native-hit reuse correction changed complete run coverage or order")
    _validate_reuse_manifest(completed, census)
    original_stage = Path(completed["inputs"]["original_complete"]["path"]).parent
    for record, corrected in zip(census, audit["files"], strict=True):
        _validate_reuse_raw_files(stage, original_stage, record, corrected)
    total = sum(record["pin"]["counts"]["rows"] for record in audit["files"])
    for phase in ("before", "after"):
        counts = audit["label_counts"][phase]
        if (
            set(counts) - {"1", "-1"}
            or any(not isinstance(count, int) or count < 0 for count in counts.values())
            or sum(counts.values()) != total
        ):
            raise ValueError("Native assignment label census does not cover the full raw PIN population")


def _validate_reuse_manifest(completed: dict, census: list[dict]) -> None:
    manifest = _validated(completed["outputs"]["search_manifest"], "native-hit reuse acquisition manifest")
    original_manifest = _validated(completed["inputs"]["fragpipe_manifest"], "original scientific acquisition manifest")
    original_rows = [line.split("\t") for line in original_manifest.read_text().splitlines()]
    rows = [line.split("\t") for line in manifest.read_text().splitlines()]
    expected_keys = {f"acquisition_{number}" for number in range(len(census))}
    if (
        len(rows) != len(census)
        or len(original_rows) != len(census)
        or set(completed["execution_inputs"]) != expected_keys
    ):
        raise ValueError("Native-hit reuse manifest changed the complete acquisition population")
    for number, (row, source, record) in enumerate(zip(rows, original_rows, census, strict=True)):
        private = completed["execution_inputs"][f"acquisition_{number}"]
        original = completed["inputs"][f"acquisition_{number}"]
        if len(row) != 4 or len(source) != 4 or row[3] != "DDA" or row[1:] != source[1:]:
            raise ValueError("Native-hit reuse manifest changed scientific population fields")
        if row[0] != private["path"] or Path(row[0]).stem != record["run"] or str(Path(row[1])) != record["experiment"]:
            raise ValueError("Native-hit reuse manifest does not bind its corrected raw-hit population")
        if str(Path(source[0]).resolve()) != original["path"] or not _content_equal(private, original):
            raise ValueError("Native-hit reuse acquisition copy differs from original scored input")
        if private["path"] == original["path"]:
            raise ValueError("Native-hit reuse confidence execution used an original acquisition directly")


def _validate_reuse_raw_files(stage: Path, original_stage: Path, record: dict, corrected: dict) -> None:
    experiment = Path(record["experiment"])
    if experiment.is_absolute() or ".." in experiment.parts:
        raise ValueError("Native-hit reuse raw outputs have unsafe experiment ownership")
    for kind, suffix in (("pin", ".pin"), ("pepxml", ".pepXML")):
        raw = record[kind]
        original = _validated(raw["original"], "original native scoring output")
        expected_original = original_stage / experiment / (record["run"] + suffix)
        expected_private = stage / experiment / (record["run"] + suffix)
        if original != expected_original or raw["private_input"]["path"] != str(expected_private):
            raise ValueError("Native-hit reuse copied another native scoring population or edited output")
        if (
            not _content_equal(raw["original"], raw["private_input"])
            or corrected[kind]["input"] != raw["private_input"]
        ):
            raise ValueError("Native-hit reuse raw input differs from its original score population")
        if corrected[kind]["output"] != raw["corrected"] or raw["corrected"]["path"] != str(expected_private):
            raise ValueError("Native-hit reuse completion and assignment audit bind different raw outputs")
        _validated(raw["corrected"], "corrected native scoring output")
        if re.fullmatch(r"[0-9a-f]{64}", corrected[kind]["score_fingerprint"]) is None:
            raise ValueError("Native assignment proof lacks a native score and row fingerprint")
    if corrected["pin"]["counts"]["rows"] < 0 or corrected["pepxml"]["counts"]["hits"] < 0:
        raise ValueError("Native assignment proof has an invalid row census")
    protein_assignments.validate_native_join_counts(corrected)


def _requested_accessions(report_files: dict[str, dict]) -> tuple[set[str], dict, set[str]]:
    requested, constituent_forms, supported = set(), defaultdict(set), set()
    for label in ("psm", "peptide"):
        for row in reports._rows(Path(report_files[label]["path"]), {"Protein", "Mapped Proteins", "Probability"}):
            proteins = reports._proteins(row)
            requested.update(proteins)
            if label == "psm" and reports._target(row) and passes_percolator_probability(row["Probability"]):
                supported.add(row["Peptide"])
                for protein in proteins:
                    if protein.startswith("a|alphanovo"):
                        constituent_forms[protein].add((row["Peptide"], row["Assigned Modifications"]))
    return requested, dict(constituent_forms), supported


def _extract_additions(source: Path, output: Path, requested: set[str]) -> tuple[dict[str, str], set[str]]:
    parents, reference = {}, set()
    protein, sequence = "", []
    with source.open("rb") as stream, output.open("xb") as target:
        for line in stream:
            if line.startswith(b">"):
                if sequence:
                    _addition_record(protein, sequence, parents, target)
                    sequence = []
                protein = line[1:].split()[0].decode("ascii")
                if protein.removeprefix("rev_").startswith("a|alphanovo"):
                    sequence = [line]
                elif not protein.startswith("rev_") and protein in requested:
                    reference.add(protein)
            elif sequence:
                sequence.append(line)
        if sequence:
            _addition_record(protein, sequence, parents, target)
    return parents, reference


def _addition_record(protein: str, lines: list[bytes], parents: dict, output: BinaryIO) -> None:
    sequence = b"".join(line.strip() for line in lines[1:]).decode("ascii")
    if not sequence or not set(sequence.encode()).issubset(peptide_inputs.AMINO_ACIDS):
        raise ValueError(f"Frozen AN parent is not a canonical unencoded peptide: {protein}")
    if protein in parents:
        raise ValueError(f"Duplicate frozen AN accession: {protein}")
    parents[protein] = sequence
    output.write(lines[0].rstrip(b"\r\n") + b"\n" + sequence.encode() + b"\n")


def _audit_parameters(original: Path, database: Path, output: Path) -> None:
    contents = original.read_text()
    changes = {"database_name": str(database), "num_threads": str(len(os.sched_getaffinity(0)))}
    for key, value in changes.items():
        contents, count = re.subn(rf"^\s*{key}\s*=.*$", f"{key} = {value}", contents, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Native inventory parameters lack a unique {key}")
    output.write_text(contents)
    first, second = (peptide_inputs._parameters(path) for path in (original, output))
    for key in changes:
        first.pop(key)
        second.pop(key)
    if first != second:
        raise ValueError("Native offered-form inventory changed search chemistry")


def _native_inventory(inputs: SearchInputs, output: Path, requested: set[str]) -> tuple[dict, set[str], dict, dict]:
    source = _validated(inputs.row["database"], "frozen target/decoy input")
    plain = output / "native_additions.faa"
    parents, reference = _extract_additions(source, plain, requested)
    targets = {protein: sequence for protein, sequence in parents.items() if not protein.startswith("rev_")}
    if len(targets) * 2 != len(parents):
        raise ValueError("Frozen AN targets and decoys are not paired in count")
    if set(parents) != set(targets) | {f"rev_{protein}" for protein in targets}:
        raise ValueError("Frozen AN decoys have different accession ownership")
    if any(len(sequence) != len(parents[f"rev_{protein}"]) for protein, sequence in targets.items()):
        raise ValueError("Frozen AN target and decoy parent lengths differ")
    counts = {"retained_targets": len(targets), "retained_decoys": len(parents) - len(targets)}
    outputs = {"plain_additions": peptide_inputs.file_identity(plain)}
    if targets:
        database = peptide_inputs.prepare_database(plain, output / "inventory_database/additions.faa")
        parameters, forms = output / "inventory.params", output / "native_forms.jsonl"
        _audit_parameters(Path(inputs.completed["outputs"]["parameters"]["path"]), Path(database["path"]), parameters)
        java = _validated(inputs.completed["inputs"]["java"], "searched native inventory Java executable")
        peptide_inputs.native_forms(java, Path(inputs.completed["outputs"]["adapter"]["path"]), parameters, forms)
        candidates = pd.DataFrame(
            [
                {
                    "candidate_id": protein,
                    "protein_id": protein,
                    "sequence": peptides.normalize_peptide_sequence(sequence),
                }
                for protein, sequence in targets.items()
            ]
        )
        products, native_counts = search_space._native_products(forms, candidates)
        counts.update(native_counts)
        outputs.update(
            encoded_additions=database,
            native_parameters=peptide_inputs.file_identity(parameters),
            native_forms=peptide_inputs.file_identity(forms),
        )
    else:
        products = []
        if inputs.row["name"] != "pooled_standard" and not inputs.row["name"].endswith("_standard"):
            raise ValueError("Augmented batch contains no retained AN parents")
    product_path = output / "searchable_products.parquet"
    pq.write_table(pa.Table.from_pylist(products, schema=search_space.PRODUCT_SCHEMA), product_path, compression="zstd")
    frame = pd.read_parquet(product_path)
    inventory = reports._appended_form_inventory(frame, set(targets), inputs.settings)
    outputs["searchable_products"] = peptide_inputs.file_identity(product_path)
    return inventory, reference, outputs, counts


def _primary_source(row: dict, reference: set[str], inventory: dict, settings: screening.ScreenSettings) -> dict:
    primary = (row["Protein"] or "").split()[0] if row["Protein"] else ""
    appended = (
        primary in inventory
        and reports._reported_form(row["Peptide"], row["Assigned Modifications"], settings) in inventory[primary]
    )
    known_reference = primary in reference
    return {
        "primary_appended_assignment": appended,
        "primary_reference_assignment": known_reference,
        "primary_unresolved_assignment": not (appended or known_reference),
    }


def _sources(row: dict, reference: set[str], inventory: dict, settings: screening.ScreenSettings) -> dict:
    return reports._source_assignments(row, reference, inventory, settings) | _primary_source(
        row, reference, inventory, settings
    )


def _flush(writer: pq.ParquetWriter, rows: list[dict], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def _psm_form_support(reported: dict, inventory: dict, settings: screening.ScreenSettings) -> dict:
    supported = defaultdict(set)
    for protein, forms in reported.items():
        offered = inventory.get(protein, set())
        sequences = {form[0] for form in offered}
        for sequence, assigned in forms:
            if peptides.normalize_peptide_sequence(sequence) not in sequences:
                continue
            form = reports._reported_form(sequence, assigned, settings)
            if form in offered:
                supported[protein].add(form)
    return dict(supported)


def _mass_token_matches(token: str, expected: float) -> bool:
    precision = len(token.partition(".")[2])
    return abs(float(token) - expected) <= 0.5 * 10 ** (-precision) + 0.0001


def _ion_form(row: dict, settings: screening.ScreenSettings) -> tuple[str, str, str] | None:
    sequence, modified, _charge = reports._ion_key(row, psm=False)
    tokens = list(re.finditer(r"([A-Z])(?:\[([+-]?\d+(?:\.\d+)?)\])?", modified))
    if "".join(token.group() for token in tokens) != modified or "".join(token[1] for token in tokens) != sequence:
        return None
    if set(sequence) - screening.PHYSICAL_AA_MASS.keys():
        return None
    oxidation = []
    for site, token in enumerate(tokens, 1):
        aa, mass = token.groups()
        expected = screening.PHYSICAL_AA_MASS[aa]
        if aa == "C":
            expected += screening.MOD_MASS[screening.CAM_MODIFICATION]
        if mass is None:
            continue
        if aa == "M" and _mass_token_matches(mass, expected + screening.MOD_MASS[screening.OXIDATION]):
            oxidation.append(site)
        elif not _mass_token_matches(mass, expected):
            return None
    if len(oxidation) > settings.max_variable_mods:
        return None
    mods, sites, _mass = screening._chemistry(
        sequence,
        ";".join(screening.OXIDATION for _ in oxidation),
        ";".join(map(str, oxidation)),
        settings,
        protein_nterm=False,
    )
    return peptides.normalize_peptide_sequence(sequence), mods, sites


def _peptide_sources(row: dict, reference: set[str], inventory: dict, constituents: dict) -> dict:
    proteins = reports._proteins(row)
    norm = peptides.normalize_peptide_sequence(row["Peptide"])
    reported = [protein for protein in proteins if protein in inventory]
    forms = {
        protein: sorted(form for form in constituents.get(protein, set()) if form[0] == norm) for protein in reported
    }
    supported = [protein for protein in reported if forms[protein]]
    known_reference = any(protein in reference for protein in proteins)
    unknown = [protein for protein in proteins if protein not in reference and protein not in inventory]
    primary = row["Protein"].split()[0] if row["Protein"] else ""
    return {
        "reference_assignment": known_reference,
        "appended_assignment": bool(supported),
        "unresolved_assignment": not primary
        or row["Mapped Proteins"] is None
        or bool(unknown)
        or not (known_reference or supported),
        "primary_reference_assignment": primary in reference,
        "primary_appended_assignment": primary in supported,
        "primary_unresolved_assignment": primary not in reference and primary not in supported,
        "protein_ids": json.dumps(proteins),
        "appended_protein_ids": json.dumps(supported),
        "rejected_appended_protein_ids": json.dumps([protein for protein in reported if protein not in supported]),
        "unresolved_protein_ids": json.dumps(unknown),
        "source_audit_basis": "accepted_target_PSM_or_ion_forms",
        "supported_constituent_forms": json.dumps({protein: forms[protein] for protein in supported}, sort_keys=True),
    }


def _write_peptide_report(
    inputs: SearchInputs, output: Path, reference: set[str], inventory: dict, support: tuple[dict, set[str]]
) -> tuple[set, dict]:
    constituents, supporting = support
    peptide_members, counts, rows = set(), Counter(), []
    _, condition, arm = _ownership(inputs.row["name"])
    required = {"Peptide", "Protein", "Mapped Proteins", "Assigned Modifications", "Probability"}
    with pq.ParquetWriter(output / "peptide_report.parquet", PEPTIDE_SCHEMA, compression="zstd") as writer:
        for ordinal, row in enumerate(reports._rows(Path(inputs.reports["peptide"]["path"]), required), 2):
            counts["peptide_report_rows"] += 1
            if not reports._target(row):
                continue
            if row["Peptide"] not in supporting:
                counts["peptide_rows_without_qualifying_psm"] += 1
                continue
            peptide_members.add(row["Peptide"])
            sources = _peptide_sources(row, reference, inventory, constituents)
            rows.append(
                {
                    "search_name": inputs.row["name"],
                    "condition": condition,
                    "arm": arm,
                    "sequence": row["Peptide"],
                    "normalized_sequence": peptides.normalize_peptide_sequence(row["Peptide"]),
                    "assigned_modifications": row["Assigned Modifications"],
                    "primary_protein": row["Protein"],
                    "report_row": ordinal,
                    **sources,
                    "report_raw": json.dumps(row, sort_keys=True),
                }
            )
            counts["accepted_peptide_report_rows"] += 1
            counts["peptide_primary_unresolved_assignments"] += int(sources["primary_unresolved_assignment"])
            counts["peptide_rejected_an_assignments"] += bool(json.loads(sources["rejected_appended_protein_ids"]))
            if len(rows) == BATCH_ROWS:
                _flush(writer, rows, PEPTIDE_SCHEMA)
        _flush(writer, rows, PEPTIDE_SCHEMA)
    return peptide_members, dict(counts)


def _membership(
    inputs: SearchInputs, output: Path, reference: set[str], inventory: dict, support: tuple[dict, set[str]]
) -> tuple[set, set, dict]:
    psm_forms, supporting = support
    ion_members, counts = set(), Counter()
    constituents = _psm_form_support(psm_forms, inventory, inputs.settings)
    required_ions = {"Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Mapped Proteins", "Probability"}
    for row in reports._rows(Path(inputs.reports["ion"]["path"]), required_ions):
        counts["ion_report_rows"] += 1
        if reports._target(row):
            ion_members.add(reports._ion_key(row, psm=False))
            owners = [protein for protein in reports._proteins(row) if protein in inventory]
            if not owners:
                continue
            form = _ion_form(row, inputs.settings)
            for protein in owners:
                if form in inventory[protein]:
                    constituents.setdefault(protein, set()).add(form)
    peptide_members, peptide_counts = _write_peptide_report(
        inputs, output, reference, inventory, (constituents, supporting)
    )
    counts.update(peptide_counts)
    counts["peptide_supported_constituent_forms"] = sum(map(len, constituents.values()))
    return peptide_members, ion_members, dict(counts)


def _mass_fields(row: dict) -> dict:
    columns = {
        "calculated_mass": "Calculated Peptide Mass",
        "observed_mass": "Calibrated Observed Mass",
        "precursor_mz": "Observed M/Z",
        "retention": "Retention",
    }
    values = {label: float(row[column]) for label, column in columns.items()}
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("Accepted observation has nonfinite native mass or retention")
    if any(values[key] <= 0 for key in ("calculated_mass", "observed_mass", "precursor_mz")) or values["retention"] < 0:
        raise ValueError("Accepted observation has nonphysical native mass or retention")
    return values


def _observation(inputs: SearchInputs, ordinal: int, row: dict, sources: dict, member: tuple) -> dict:
    fold, condition, arm = _ownership(inputs.row["name"])
    run, scan, charge = reports._spectrum_owner(row, set(inputs.row["run_stems"]))
    sequence, modified, _ = reports._ion_key(row, psm=True)
    return {
        "observation_id": f"{inputs.row['name']}:{run}:{scan}:{charge}",
        "search_name": inputs.row["name"],
        "fold": fold,
        "condition": condition,
        "arm": arm,
        "run": run,
        "scan": scan,
        "charge": charge,
        "spectrum": row["Spectrum"],
        "sequence": sequence,
        "normalized_sequence": peptides.normalize_peptide_sequence(sequence),
        "modified_form": modified,
        "assigned_modifications": row["Assigned Modifications"],
        **_mass_fields(row),
        "protein_start": row["Protein Start"],
        "primary_protein": row["Protein"],
        "psm_report_row": ordinal,
        "target": True,
        "accepted": True,
        "peptide_report_member": member[0],
        "ion_report_member": member[1],
        **sources,
        "psm_raw": json.dumps(row, sort_keys=True),
    }


def _assignment(observation: dict) -> dict:
    return {
        "observation_id": observation["observation_id"],
        "normalized_sequence": observation["normalized_sequence"],
        "arm": observation["arm"],
        "primary_protein": observation["primary_protein"],
        "protein_ids": json.loads(observation["protein_ids"]),
        "appended_proteins": json.loads(observation["appended_protein_ids"]),
        "rejected_appended_proteins": json.loads(observation["rejected_appended_protein_ids"]),
        "unresolved_proteins": json.loads(observation["unresolved_protein_ids"]),
    }


def _stream_observations(
    inputs: SearchInputs, output: Path, reference: set[str], inventory: dict, members: tuple[set, set]
) -> dict:
    peptide_members, ion_members = members
    counts, seen, observed_runs, observations, assignments = Counter(), set(), set(), [], []
    runs = set(inputs.row["run_stems"])
    required = {
        "Spectrum",
        "Peptide",
        "Modified Peptide",
        "Charge",
        "Protein",
        "Mapped Proteins",
        "Probability",
        "Assigned Modifications",
        "Calculated Peptide Mass",
        "Calibrated Observed Mass",
        "Observed M/Z",
        "Retention",
        "Protein Start",
    }
    with (
        pq.ParquetWriter(output / "accepted.parquet", OBS_SCHEMA, compression="zstd") as writer,
        pq.ParquetWriter(output / "assignments.parquet", ASSIGN_SCHEMA, compression="zstd") as source_writer,
    ):
        for ordinal, row in enumerate(reports._rows(Path(inputs.reports["psm"]["path"]), required), 2):
            counts["psm_report_rows"] += 1
            owner = reports._spectrum_owner(row, runs)
            if owner in seen:
                raise ValueError(f"Duplicate report-owned spectrum/charge: {owner}")
            seen.add(owner)
            observed_runs.add(owner[0])
            key = reports._ion_key(row, psm=True)
            membership = key[0] in peptide_members, key in ion_members
            accepted = (
                reports._target(row)
                and passes_percolator_probability(row["Probability"])
                and (inputs.row["name"].startswith("pooled_") or all(membership))
            )
            if not accepted:
                counts["excluded_decoy_or_literal_intersection"] += 1
                continue
            sources = _sources(row, reference, inventory, inputs.settings)
            observation = _observation(inputs, ordinal, row, sources, membership)
            observations.append(observation)
            assignments.append(_assignment(observation))
            counts["accepted_psms"] += 1
            counts["rejected_an_assignments"] += bool(json.loads(sources["rejected_appended_protein_ids"]))
            for key in (*SOURCE_FLAGS, *PRIMARY_FLAGS):
                counts[key] += int(sources[key])
            if len(observations) == BATCH_ROWS:
                _flush(writer, observations, OBS_SCHEMA)
                _flush(source_writer, assignments, ASSIGN_SCHEMA)
        _flush(writer, observations, OBS_SCHEMA)
        _flush(source_writer, assignments, ASSIGN_SCHEMA)
    counts["runs_with_report_psms"] = len(observed_runs)
    counts["runs_without_report_psms"] = len(runs - observed_runs)
    return dict(counts)


def _producers() -> dict:
    modules = {
        "results": Path(__file__),
        "psm_probability": Path(entrapment.__file__),
        "report_helpers": Path(reports.__file__),
        "native_products": Path(search_space.__file__),
        "chemistry": Path(screening.__file__),
        "normalization": Path(peptides.__file__),
        "mass_equivalence": Path(mass_equivalent.__file__),
        "peptide_inputs": Path(peptide_inputs.__file__),
        "yield_comparison": Path(comparison.__file__),
        "modification_translator": Path(reports.evidence.__file__),
        "native_hit_reuse": Path(native_hits.__file__),
        "native_assignment_normalization": Path(protein_assignments.__file__),
        "assignment_files": Path(protein_assignments.assignment_files.__file__),
        "file_relations": Path(protein_assignments.relations.__file__),
        "fragpipe_runtime": Path(fragpipe.__file__),
    }
    return {name: peptide_inputs.file_identity(path) for name, path in modules.items()}


def _new_output(run_root: Path, output: Path | None, relative: str) -> Path:
    path = (run_root / relative if output is None else output).resolve()
    if not path.is_relative_to(run_root / "reporting"):
        raise ValueError("Report outputs must stay in this generation's reporting workspace")
    if any(path.is_relative_to(run_root / name) for name in ("searches", "inputs", "pilot")):
        raise ValueError("Reporting outputs cannot overwrite source searches or immutable inputs")
    if "pool-mann-projects" in path.parts:
        raise ValueError("Reporting outputs cannot enter read-only shared input storage")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _refresh_finish(checks: _JoinChecks) -> None:
    for path, identity in checks.identities.items():
        if path in checks.digests:
            _validated(identity, "refresh input before publication")
        else:
            checks.validate(identity, "authenticated unconsumed historical input", digest=False)


def _historical_refresh_source(identity: dict, checks: _JoinChecks) -> tuple[dict, dict, dict]:
    source = _load(checks.validate(identity, "published eleven-search summary"))
    if source["schema"] != RESULTS_SCHEMA or source["status"] != "complete" or source["scope"] != "all":
        raise ValueError("Probability refresh requires a complete eleven-search summary")
    if set(source["inputs"]["search_reports"]) != set(EXPECTED_SEARCHES):
        raise ValueError("Probability refresh requires exactly the eleven published search populations")
    policy = source["policy"]
    if (
        policy["mass_groups"] != POLICY["mass_groups"]
        or policy["mass_group_an_only"] != POLICY["mass_group_an_only"]
        or policy["reinjection_acceptance"]["target_only"] is not True
        or policy["reinjection_acceptance"]["thresholds"] != {"psm": 0.01, "ion": 0.01, "peptide": 0.01}
        or policy["pooled_acceptance"]
        != "target membership in independently accepted PSM or peptide report; no additional ion/peptide gate for pooled PSMs"
    ):
        raise ValueError("Published report endpoint definitions do not match the explicit refresh source contract")
    selected = _load(checks.validate(source["inputs"]["prepared"], "selected historical search preparation"))
    if selected["status"] != "complete" or selected["schema"] != "fig5_intact_search_preparation/v1":
        raise ValueError("Historical search preparation is incomplete")
    if {row["name"] for row in selected["searches"]} != set(EXPECTED_SEARCHES):
        raise ValueError("Historical preparation does not own the exact search population")
    reports_by_name = {}
    for name, report_identity in source["inputs"]["search_reports"].items():
        report = _load(checks.validate(report_identity, f"historical report {name}"))
        if report["schema"] != REPORT_SCHEMA or report["status"] != "complete" or report["search_name"] != name:
            raise ValueError("Historical report has incomplete or conflicting search ownership")
        if report["policy"] != policy or report["qualification"] != source["qualification"]:
            raise ValueError("Historical reports have different scientific definitions or qualifications")
        for producer in report["producers"].values():
            checks.validate(producer, "historical reporting producer")
        reports_by_name[name] = report
    return source, selected, reports_by_name


def prepare_refresh(source_summary: Path, run_root: Path) -> Path:
    """Bind a fresh reporting generation to an immutable published eleven-search cohort."""
    checks = _JoinChecks({})
    source_identity = peptide_inputs.file_identity(source_summary.resolve())
    source, selected, historical = _historical_refresh_source(source_identity, checks)
    producers = _producers()
    rows = []
    for row in selected["searches"]:
        report = historical[row["name"]]
        adopted = copy.deepcopy(row)
        adopted["historical_reporting"] = {
            "report": source["inputs"]["search_reports"][row["name"]],
            **{key: report["inputs"][key] for key in REFRESH_RECEIPTS},
        }
        rows.append(adopted)
    record = {
        "schema": REFRESH_SCHEMA,
        "status": "complete",
        "execution": REFRESH_EXECUTION,
        "source_summary": source_identity,
        "selected_preparation": source["inputs"]["prepared"],
        "historical_preparations": source["inputs"]["preparations"],
        "historical_reports": source["inputs"]["search_reports"],
        "policy": POLICY,
        "producers": producers,
        "searches": rows,
        **{
            key: selected[key]
            for key in (
                "catalog",
                "common_reference",
                "original_preparation",
                "historical_acquisitions",
                "qualification",
            )
        },
    }
    _refresh_finish(checks)
    for identity in producers.values():
        _validated(identity, "refresh preparation producer")
    run_root = run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    relations.atomic_complete(run_root / "PREPARED.json", record, exclusive=True)
    return run_root / "PREPARED.json"


def validate_refresh_preparation(run_root: Path) -> dict:
    """Validate fresh policy, historical ownership and both producer generations."""
    checks = _JoinChecks({})
    prepared = _load(run_root / "PREPARED.json")
    if prepared["schema"] != REFRESH_SCHEMA or prepared["status"] != "complete":
        raise ValueError("Probability-refresh preparation is incomplete or has another schema")
    if prepared["execution"] != REFRESH_EXECUTION or prepared["policy"] != POLICY:
        raise ValueError("Probability-refresh scientific policy changed")
    if prepared["producers"] != _producers():
        raise ValueError("Probability-refresh consumer producers changed")
    source, selected, historical = _historical_refresh_source(prepared["source_summary"], checks)
    if (
        prepared["selected_preparation"] != source["inputs"]["prepared"]
        or prepared["historical_preparations"] != source["inputs"]["preparations"]
        or prepared["historical_reports"] != source["inputs"]["search_reports"]
    ):
        raise ValueError("Probability refresh changed its original preparation or report ownership")
    _validate_refresh_searches(prepared, selected, historical, checks)
    for key in ("catalog", "common_reference", "original_preparation", "historical_acquisitions", "qualification"):
        if prepared[key] != selected[key]:
            raise ValueError("Probability refresh changed the frozen cohort or screening qualification")
    return prepared


def _validate_refresh_searches(prepared: dict, selected: dict, historical: dict, checks: _JoinChecks) -> None:
    expected_rows = {row["name"]: row for row in selected["searches"]}
    if len(prepared["searches"]) != len(EXPECTED_SEARCHES):
        raise ValueError("Probability refresh changed its exact search population")
    for row in prepared["searches"]:
        original = {key: value for key, value in row.items() if key != "historical_reporting"}
        if original != expected_rows.pop(row["name"]):
            raise ValueError("Probability refresh changed a frozen scientific search definition")
        report = historical[row["name"]]
        if row["historical_reporting"] != {
            "report": prepared["historical_reports"][row["name"]],
            **{key: report["inputs"][key] for key in REFRESH_RECEIPTS},
        }:
            raise ValueError("Probability refresh changed historical native/confidence receipts")
        old = _load(checks.validate(report["inputs"]["prepared"], "historical report preparation"))
        original_rows = [item for item in old["searches"] if item["name"] == row["name"]]
        if len(original_rows) != 1:
            raise ValueError("Historical preparation does not own its report population")
        _join_scientific_row(original_rows[0], original, checks)
        for key in ("settings", "originals", "run_stems"):
            if report[key] != original_rows[0][key]:
                raise ValueError("Historical report changed its prepared scientific ownership")


def _refresh_copy(identity: dict, target: Path, checks: _JoinChecks) -> Path:
    source = checks.validate(identity, "consumed historical report artifact")
    with source.open("rb") as reader, target.open("xb") as writer:
        digest = hashlib.sha256()
        while chunk := reader.read(8 * 1024**2):
            digest.update(chunk)
            writer.write(chunk)
    if digest.hexdigest() != identity["sha256"]:
        raise ValueError("Historical report changed while staging private processing input")
    return target


def _refresh_reference(path: Path, inventory: dict) -> set[str]:
    references = set()
    appended = set(inventory)
    for batch in relations.scan_batches(path):
        for row in batch.to_pylist():
            proteins = set(json.loads(row["protein_ids"]))
            unknown = set(json.loads(row["unresolved_protein_ids"]))
            references.update(proteins - appended - unknown)
    for batch in relations.scan_batches(path):
        for row in batch.to_pylist():
            proteins = set(json.loads(row["protein_ids"]))
            unknown = proteins - references - appended
            primary = (row["primary_protein"] or "").split()[0] if row["primary_protein"] else ""
            if (
                unknown != set(json.loads(row["unresolved_protein_ids"]))
                or bool(proteins & references) != row["reference_assignment"]
                or (primary in references) != row["primary_reference_assignment"]
            ):
                raise ValueError("Historical audited reference accession membership is inconsistent")
    return references


def _refresh_psm_row(row: dict, forms: dict, supporting: set, counts: Counter, *, dense: bool) -> bool:
    raw = json.loads(row["psm_raw"])
    if not passes_percolator_probability(raw["Probability"]):
        return False
    if dense:
        supporting.add(raw["Peptide"])
        for protein in reports._proteins(raw):
            if protein.startswith("a|alphanovo"):
                forms[protein].add((raw["Peptide"], raw["Assigned Modifications"]))
    counts["accepted_psms"] += 1
    counts["rejected_an_assignments"] += bool(json.loads(row["rejected_appended_protein_ids"]))
    for key in (*SOURCE_FLAGS, *PRIMARY_FLAGS):
        counts[key] += int(row[key])
    return True


def _refresh_psms(source: Path, work: Path, historical: dict) -> tuple[dict, dict, set[str]]:
    counts = Counter(dict.fromkeys(("accepted_psms", "rejected_an_assignments", *SOURCE_FLAGS, *PRIMARY_FLAGS), 0))
    before, forms, supporting = Counter(), defaultdict(set), set()
    dense = historical["counts"]["accepted_psms"] == historical["counts"]["psm_report_rows"]
    ordinal = 2
    with (
        pq.ParquetFile(source) as reader,
        pq.ParquetWriter(work / "accepted.parquet", OBS_SCHEMA, compression="zstd") as writer,
        pq.ParquetWriter(work / "assignments.parquet", ASSIGN_SCHEMA, compression="zstd") as assignments,
    ):
        if reader.schema_arrow != OBS_SCHEMA:
            raise ValueError("Historical accepted observation schema changed")
        for batch in reader.iter_batches(batch_size=BATCH_ROWS, use_threads=False):
            selected, sources = [], []
            for row in batch.to_pylist():
                if row["accepted"] is not True or row["target"] is not True:
                    raise ValueError("Historical accepted report contains an unaccepted or decoy observation")
                if dense and row["psm_report_row"] != ordinal:
                    raise ValueError("Complete historical PSM reuse does not cover every original report ordinal")
                ordinal += 1
                before["accepted_psms"] += 1
                for key in (*SOURCE_FLAGS, *PRIMARY_FLAGS):
                    before[key] += int(row[key])
                if not _refresh_psm_row(row, forms, supporting, counts, dense=dense):
                    continue
                selected.append(row)
                sources.append(_assignment(row))
            _flush(writer, selected, OBS_SCHEMA)
            _flush(assignments, sources, ASSIGN_SCHEMA)
    for key in ("accepted_psms", *SOURCE_FLAGS, *PRIMARY_FLAGS):
        if before[key] != historical["counts"].get(key, 0):
            raise ValueError("Historical accepted PSM/source census changed")
    counts["psm_report_rows"] = historical["counts"]["psm_report_rows"]
    counts["excluded_decoy_or_literal_intersection"] = counts["psm_report_rows"] - counts["accepted_psms"]
    counts["runs_with_report_psms"] = historical["counts"]["runs_with_report_psms"]
    counts["runs_without_report_psms"] = historical["counts"]["runs_without_report_psms"]
    return dict(counts), dict(forms), supporting


def _refresh_historical_search(prepared: dict, name: str, checks: _JoinChecks) -> tuple[dict, dict]:
    historical = _load(checks.validate(prepared["historical_reports"][name], "historical report receipt"))
    completed = _load(checks.validate(historical["inputs"]["search_complete"], "historical confidence completion"))
    matched = _load(checks.validate(historical["inputs"]["matched_complete"], "historical matched search"))
    audit = _load(checks.validate(historical["inputs"]["assignment_proof"], "historical native assignment proof"))
    if (
        not _reused_native_hits(completed)
        or completed["status"] != "complete"
        or matched["status"] != "complete"
        or matched["name"] != name
        or matched["preparation"] != historical["inputs"]["prepared"]
        or matched["search"] != historical["inputs"]["search_complete"]
        or matched["qualification"] != historical["qualification"]
        or audit["schema"] != "dda_native_assignments/v1"
        or audit["status"] != "complete"
        or audit["rows_dropped"] != 0
        or audit["inventory"]["offered_forms"] != completed["outputs"]["assignment_inventory"]
        or historical["inputs"]["assignment_inventory"] != completed["outputs"]["assignment_inventory"]
        or historical["inputs"]["assignment_proof"] != completed["outputs"]["assignment_proof"]
    ):
        raise ValueError("Historical report lacks complete corrected native/confidence ownership")
    expected = {
        str(Path(record["path"]).relative_to(Path(historical["inputs"]["search_complete"]["path"]).parent)): record
        for record in historical["reports"].values()
    }
    if completed["reports"] != expected:
        raise ValueError("Historical confidence completion binds other reports")
    for identity in (*historical["reports"].values(), historical["inputs"]["assignment_inventory"]):
        checks.validate(identity, "authenticated historical confidence input", digest=False)
    settings = matched["matched_native_settings"]
    if (
        settings["original"] != historical["inputs"]["original_parameters"]
        or settings["executed"] != historical["inputs"]["native_parameters"]
        or settings["executed"] != completed["outputs"]["parameters"]
        or settings["equal_except"] != ["database_name", "num_threads"]
    ):
        raise ValueError("Historical native chemistry differs from its matched confidence search")
    _native_settings(
        checks.validate(settings["original"], "historical original chemistry"),
        checks.validate(settings["executed"], "historical executed chemistry"),
    )
    return historical, completed


def refresh_search(run_root: Path, search_name: str) -> Path:
    """Recompute accepted reports from bound historical confidence without searching again."""
    run_root = run_root.resolve()
    prepared = validate_refresh_preparation(run_root)
    _ownership(search_name)
    row = next(row for row in prepared["searches"] if row["name"] == search_name)
    checks = _JoinChecks({})
    historical, completed = _refresh_historical_search(prepared, search_name, checks)
    producers = _producers()
    preparation = peptide_inputs.file_identity(run_root / "PREPARED.json")
    checks.validate(preparation, "fresh reporting preparation")
    output = _new_output(run_root, None, f"reporting/searches/{search_name}")
    published = []
    try:
        with TemporaryDirectory(prefix="figure5-report-refresh-") as temporary:
            work = Path(temporary)
            accepted = _refresh_copy(historical["outputs"]["accepted"], work / "old_accepted.parquet", checks)
            old_peptides = _refresh_copy(historical["outputs"]["peptide_report"], work / "old_peptides.parquet", checks)
            products = _refresh_copy(historical["outputs"]["searchable_products"], work / "products.parquet", checks)
            counts, psm_forms, supporting = _refresh_psms(accepted, work, historical)
            settings = _screen_settings(
                _native_settings(
                    checks.validate(historical["inputs"]["original_parameters"], "original native chemistry"),
                    checks.validate(historical["inputs"]["native_parameters"], "executed native chemistry"),
                )
            )
            product_frame = pd.read_parquet(products)
            inventory = reports._appended_form_inventory(product_frame, set(product_frame.protein_id), settings)
            reference = _refresh_reference(old_peptides, inventory)
            local_reports = {}
            dense = historical["counts"]["accepted_psms"] == historical["counts"]["psm_report_rows"]
            for label, identity in historical["reports"].items():
                if label == "psm" and dense:
                    continue
                path = _refresh_copy(identity, work / f"{label}.tsv", checks)
                local_reports[label] = dict(identity, path=str(path))
            if not dense:
                _requested, psm_forms, supporting = _requested_accessions(local_reports)
            inputs = SearchInputs(
                row,
                Path(historical["inputs"]["search_complete"]["path"]).parent,
                preparation,
                completed,
                {},
                {},
                local_reports,
                settings,
            )
            _peptides, _ions, peptide_counts = _membership(inputs, work, reference, inventory, (psm_forms, supporting))
            counts.update(peptide_counts)
            _refresh_finish(checks)
            outputs = {
                key: value
                for key, value in historical["outputs"].items()
                if key not in {"accepted", "assignments", "peptide_report"}
            }
            for label in ("accepted", "assignments", "peptide_report"):
                destination = output / f"{label}.parquet"
                relations._publish(work / destination.name, destination, exclusive=True)
                published.append(destination)
                outputs[label] = peptide_inputs.file_identity(destination)
        _refresh_finish(checks)
        for identity in producers.values():
            _validated(identity, "fresh reporting consumer before completion")
        record = {
            **{
                key: historical[key]
                for key in (
                    "schema",
                    "search_name",
                    "originals",
                    "reports",
                    "search_inputs",
                    "native_inventory_counts",
                    "settings",
                    "qualification",
                    "run_stems",
                )
            },
            "status": "complete",
            "execution": REFRESH_EXECUTION,
            "policy": POLICY,
            "inputs": historical["inputs"]
            | {
                "prepared": preparation,
                "historical_prepared": historical["inputs"]["prepared"],
                "historical_report": prepared["historical_reports"][search_name],
            },
            "historical_producers": historical["producers"],
            "producers": producers,
            "counts": counts,
            "outputs": outputs,
            "peptide_support_source": "complete historical PSM report ordinal coverage"
            if dense
            else "all qualifying target rows in original psm.tsv",
        }
        relations.atomic_complete(output / "COMPLETE.json", record, exclusive=True)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    return output / "COMPLETE.json"


def _validate_refreshed_report(run_root: Path, search_name: str, prepared: dict, checks: _JoinChecks) -> dict:
    historical, _completed = _refresh_historical_search(prepared, search_name, checks)
    path = run_root / "reporting/searches" / search_name / "COMPLETE.json"
    report = _load(path)
    if (
        report["schema"] != REPORT_SCHEMA
        or report["status"] != "complete"
        or report["execution"] != REFRESH_EXECUTION
        or report["policy"] != POLICY
        or report["search_name"] != search_name
        or report["producers"] != _producers()
        or report["historical_producers"] != historical["producers"]
        or report["inputs"]
        != historical["inputs"]
        | {
            "prepared": peptide_inputs.file_identity(run_root / "PREPARED.json"),
            "historical_prepared": historical["inputs"]["prepared"],
            "historical_report": prepared["historical_reports"][search_name],
        }
    ):
        raise ValueError("Refreshed report changed historical ownership, policy or current producers")
    for key in (
        "originals",
        "reports",
        "search_inputs",
        "native_inventory_counts",
        "settings",
        "qualification",
        "run_stems",
    ):
        if report[key] != historical[key]:
            raise ValueError("Refreshed report changed a frozen confidence or native input")
    if set(report["outputs"]) != set(historical["outputs"]):
        raise ValueError("Refreshed report changed the complete historical artifact population")
    for label, identity in report["outputs"].items():
        checks.validate(identity, "refreshed report output")
        if label in {"accepted", "assignments", "peptide_report"}:
            if Path(identity["path"]) != path.parent / f"{label}.parquet":
                raise ValueError("Refreshed report relabels another generation's observations")
        elif identity != historical["outputs"][label]:
            raise ValueError("Refreshed report changed an adopted native inventory")
    with pq.ParquetFile(report["outputs"]["accepted"]["path"]) as reader:
        if reader.schema_arrow != OBS_SCHEMA or reader.metadata.num_rows != report["counts"].get("accepted_psms", 0):
            raise ValueError("Refreshed accepted PSM census or schema changed")
    return report


def validate_refreshed_reports(run_root: Path, names: tuple[str, ...]) -> dict[str, dict]:
    """Validate selected refreshed populations with one shared source/artifact traversal."""
    run_root = run_root.resolve()
    if not names or len(set(names)) != len(names) or set(names) - set(EXPECTED_SEARCHES):
        raise ValueError("Refreshed report validation requires distinct declared search names")
    prepared = validate_refresh_preparation(run_root)
    checks = _JoinChecks({})
    return {name: _validate_refreshed_report(run_root, name, prepared, checks) for name in names}


def validate_refreshed_report(run_root: Path, search_name: str) -> dict:
    """Validate a fresh refresh receipt without relabeling historical native producers."""
    return validate_refreshed_reports(run_root, (search_name,))[search_name]


def prepare_search(run_root: Path, search_name: str, output: Path | None = None) -> Path:
    """Audit and reduce one completed native search in a new report workspace.

    Parameters
    ----------
    run_root : pathlib.Path
        Intact generation containing PREPARED.json and searches/.
    search_name : str
        Exact owned search name from PREPARED.json.
    output : pathlib.Path or None, optional
        New stage directory; defaults to reporting/searches/<search_name>.

    Returns
    -------
    pathlib.Path
        Completion record for the report and offered-form inventory.
    """
    started = time.monotonic()
    producers = _producers()
    run_root = run_root.resolve()
    _ownership(search_name)
    inputs = _validate_search_records(run_root, search_name)
    output = _new_output(run_root, output, f"reporting/searches/{search_name}")
    sink = logger.add(output / "reporting.log", mode="x")
    try:
        logger.info("Preparing native intact inventory and accepted reports: {}", search_name)
        requested, psm_forms, supporting = _requested_accessions(inputs.reports)
        inventory, reference, inventory_outputs, inventory_counts = _native_inventory(inputs, output, requested)
        peptide_members, ion_members, counts = _membership(
            inputs, output, reference, inventory, (psm_forms, supporting)
        )
        counts.update(_stream_observations(inputs, output, reference, inventory, (peptide_members, ion_members)))
        for identity in (
            *inputs.bindings.values(),
            *inputs.reports.values(),
            *producers.values(),
        ):
            _validated(identity, "report input after reduction")
        outputs = {
            label: peptide_inputs.file_identity(output / filename)
            for label, filename in (
                ("accepted", "accepted.parquet"),
                ("assignments", "assignments.parquet"),
                ("peptide_report", "peptide_report.parquet"),
            )
        }
        outputs.update(inventory_outputs)
        completed = {
            "schema": REPORT_SCHEMA,
            "status": "complete",
            "search_name": search_name,
            "inputs": inputs.bindings,
            "originals": inputs.row["originals"],
            "reports": inputs.reports,
            "search_inputs": inputs.completed["inputs"],
            "policy": POLICY,
            "producers": producers,
            "outputs": outputs,
            "counts": counts,
            "native_inventory_counts": inventory_counts,
            "settings": inputs.row["settings"],
            "qualification": inputs.matched["qualification"],
            "run_stems": inputs.row["run_stems"],
            "wall_seconds": time.monotonic() - started,
        }
        _record(output / "COMPLETE.json", completed)
        logger.info("Completed {} report: {} accepted PSMs", search_name, counts.get("accepted_psms", 0))
        return output / "COMPLETE.json"
    finally:
        logger.remove(sink)


def _rules() -> dict[str, tuple[str, ...]]:
    rules = {key: set(values) for key, values in mass_equivalent.build_swap_table().items()}
    for first, second in (("D", "N"), ("E", "Q")):
        rules[first].remove(second)
    result = {key: tuple(sorted(values)) for key, values in rules.items() if values}
    for first, seconds in result.items():
        for second in seconds:
            if first not in result[second]:
                raise ValueError("Sequence grouping contains a directional rule")
            difference = sum(mass_equivalent.AA_MASS[aa] for aa in first) - sum(
                mass_equivalent.AA_MASS[aa] for aa in second
            )
            if abs(difference) >= mass_equivalent.MASS_TOL:
                raise ValueError("Sequence grouping contains a non-equivalent mass rule")
    return result


def _group_worker(index: dict, rules: dict) -> None:
    global WORKER_INDEX, WORKER_RULES
    WORKER_INDEX, WORKER_RULES = index, rules


def _edges(task: tuple[int, list[str]]) -> tuple[int, int, list[tuple[int, int]]]:
    begin, sequences = task
    edges = []
    for offset, sequence in enumerate(sequences):
        left = begin + offset
        for variant in mass_equivalent.generate_variants(sequence, WORKER_RULES, max_substitutions=1):
            right = WORKER_INDEX.get(variant)
            if right is not None and right > left:
                edges.append((left, right))
    return begin, len(sequences), sorted(edges)


def _find(parent: array, index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def _join(parent: array, sizes: array, left: int, right: int) -> None:
    left, right = _find(parent, left), _find(parent, right)
    if left == right:
        return
    if sizes[left] < sizes[right]:
        left, right = right, left
    parent[right] = left
    sizes[left] += sizes[right]


def _edge_batches(
    sequences: list[str], index: dict, rules: dict, workers: int
) -> Iterator[tuple[int, int, list[tuple[int, int]]]]:
    tasks = iter((begin, sequences[begin : begin + GROUP_BATCH]) for begin in range(0, len(sequences), GROUP_BATCH))
    if workers == 1:
        _group_worker(index, rules)
        for task in tasks:
            yield _edges(task)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        # Workers use pure sequence operations and share the imported annotation
        # libraries and observed index instead of copying them into every process.
        mp_context=multiprocessing.get_context("fork"),
        initializer=_group_worker,
        initargs=(index, rules),
    ) as pool:
        pending = set()
        for _ in range(workers * 2):
            task = next(tasks, None)
            if task is not None:
                pending.add(pool.submit(_edges, task))
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                task = next(tasks, None)
                if task is not None:
                    pending.add(pool.submit(_edges, task))


def mass_groups(sequences: set[str], workers: int = 1) -> pd.DataFrame:
    """Group observed normalized sequences using symmetric one-step mass edges.

    Parameters
    ----------
    sequences : set of str
        Observed I/L-normalized sequence population; unseen intermediates are absent.
    workers : int, optional
        Positive CPU worker count; queued work is bounded by twice this number.

    Returns
    -------
    pandas.DataFrame
        One normalized_sequence/group_id association per observed sequence.
    """
    if workers < 1 or len(sequences) >= 2**32:
        raise ValueError("Invalid CPU count or sequence population exceeds the uint32 representation")
    ordered = sorted(sequences)
    if not ordered:
        return pd.DataFrame({column: pd.Series(dtype="string") for column in ("normalized_sequence", "group_id")})
    if any(peptides.normalize_peptide_sequence(value) != value for value in ordered):
        raise ValueError("Sequence grouping requires normalized observed inputs")
    index = {sequence: offset for offset, sequence in enumerate(ordered)}
    parent, sizes = array("I", range(len(ordered))), array("I", [1]) * len(ordered)
    completed, processed = set(), 0
    for begin, count, edges in _edge_batches(ordered, index, _rules(), workers):
        if begin in completed:
            raise ValueError("Duplicate mass-group work unit")
        completed.add(begin)
        processed += count
        for left, right in edges:
            _join(parent, sizes, left, right)
    if processed != len(ordered) or completed != set(range(0, len(ordered), GROUP_BATCH)):
        raise ValueError("Sequence mass-group coverage is incomplete")
    representatives, groups = {}, []
    for offset, sequence in enumerate(ordered):
        groups.append(representatives.setdefault(_find(parent, offset), sequence))
    return pd.DataFrame({"normalized_sequence": ordered, "group_id": groups})


def _validated_reports(run_root: Path, names: tuple[str, ...]) -> dict[str, dict]:
    prepared = peptide_inputs.file_identity(run_root / "PREPARED.json")
    if _load(run_root / "PREPARED.json")["schema"] == REFRESH_SCHEMA:
        return validate_refreshed_reports(run_root, names)
    stages = {}
    for name in names:
        path = run_root / "reporting/searches" / name / "COMPLETE.json"
        record = _load(path)
        if record["schema"] != REPORT_SCHEMA or record["status"] != "complete" or record["search_name"] != name:
            raise ValueError(f"Report incomplete or has incorrect ownership: {name}")
        if record["inputs"]["prepared"] != prepared or record["policy"] != POLICY:
            raise ValueError("Report stages use different preparation or endpoint definitions")
        for identity in (*record["inputs"].values(), *record["outputs"].values(), *record["producers"].values()):
            _validated(identity, f"aggregate report binding {name}")
        stages[name] = record
    return stages


def _concatenate(stages: list[dict], label: str, output: Path, schema: pa.Schema) -> None:
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for stage in stages:
            path = stage["outputs"][label]["path"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS):
                writer.write_batch(batch)


def _reinjection_membership(stages: dict[str, dict], *, literal: bool = False) -> pd.DataFrame:
    columns = ["fold", "condition", "sequence", "normalized_sequence", *SOURCE_FLAGS]
    frames = [
        pd.read_parquet(stage["outputs"]["accepted"]["path"], columns=columns)
        for name, stage in stages.items()
        if not name.startswith("pooled_")
    ]
    frame = pd.concat(frames, ignore_index=True)
    sequence = "sequence" if literal else "normalized_sequence"
    return pd.DataFrame(frame.groupby(["fold", "condition", sequence], as_index=False)[list(SOURCE_FLAGS)].any())


def _yield_rows(grouped: pd.DataFrame) -> list[dict]:
    rows = []
    for fold in "ABC":
        part = grouped.loc[grouped.fold.eq(fold)]
        heldout = set(part.loc[part.condition.eq("heldout_augmented") & part.an_only, "group_id"])
        all12 = set(part.loc[part.condition.eq("all_injection_discovery") & part.an_only, "group_id"])
        ratio = comparison._ratio(len(heldout), len(all12))
        rows.append(
            {
                "fold": fold,
                "heldout_an_only_groups": len(heldout),
                "all12_an_only_groups": len(all12),
                "yield_percent": None if ratio["value"] is None else 100 * ratio["value"],
                "ratio_status": ratio["status"],
                "shared_an_only_groups": len(heldout & all12),
                "heldout_only_groups": len(heldout - all12),
                "all12_only_groups": len(all12 - heldout),
            }
        )
    return rows


def _reinjection_outputs(stages: dict, output: Path, workers: int) -> dict:
    membership = _reinjection_membership(stages)
    groups = mass_groups(set(membership.normalized_sequence), workers)
    member = membership.merge(groups, on="normalized_sequence", validate="many_to_one")
    grouped = member.groupby(["fold", "condition", "group_id"], as_index=False)[list(SOURCE_FLAGS)].any()
    grouped["an_only"] = grouped.appended_assignment & ~grouped.reference_assignment & ~grouped.unresolved_assignment
    membership.to_parquet(output / "reinjection_membership.parquet", index=False)
    groups.to_parquet(output / "sequence_groups.parquet", index=False)
    grouped.to_parquet(output / "reinjection_source_groups.parquet", index=False)
    yields = {"status": "complete", "policy": POLICY, "per_fold": _yield_rows(grouped)}
    _record(output / "reinjection_yields.json", yields)
    pd.DataFrame(yields["per_fold"]).to_csv(output / "reinjection_yields.tsv", sep="\t", index=False)
    comparison_rows = _identification_yields(stages, membership)
    _record(output / "identification_yields.json", {"status": "complete", "policy": POLICY, "rows": comparison_rows})
    frames = [stage for name, stage in stages.items() if not name.startswith("pooled_")]
    _concatenate(frames, "accepted", output / "reinjection_observations.parquet", OBS_SCHEMA)
    return {
        name: peptide_inputs.file_identity(output / filename)
        for name, filename in (
            ("reinjection_membership", "reinjection_membership.parquet"),
            ("sequence_groups", "sequence_groups.parquet"),
            ("reinjection_source_groups", "reinjection_source_groups.parquet"),
            ("reinjection_yields", "reinjection_yields.json"),
            ("reinjection_yields_table", "reinjection_yields.tsv"),
            ("identification_yields", "identification_yields.json"),
            ("reinjection_observations", "reinjection_observations.parquet"),
        )
    }


def _identification_yields(stages: dict, normalized: pd.DataFrame) -> list[dict]:
    rows = []
    for unit, membership in (
        ("literal_sequence", _reinjection_membership(stages, literal=True)),
        ("IL_normalized_sequence", normalized),
    ):
        sequence = "sequence" if unit == "literal_sequence" else "normalized_sequence"
        for fold in "ABC":
            part = membership.loc[membership.fold.eq(fold)]
            populations = {
                condition: set(part.loc[part.condition.eq(condition), sequence])
                for condition in comparison.CONDITIONS.values()
            }
            rows.append(comparison._metrics(populations, fold, unit))
    return rows


def _pooled_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for norm, group in frame.groupby("normalized_sequence", sort=True):
        appended = bool(group.primary_appended_assignment.any())
        reference = bool(group.primary_reference_assignment.any())
        unknown = bool(group.primary_unresolved_assignment.any())
        rows.append(
            {
                "normalized_sequence": norm,
                "any_appended_primary": appended,
                "any_reference_primary": reference,
                "reference_only_primary": reference and not appended,
                "unknown_primary": unknown,
                "appended": appended,
                "reference": reference and not appended,
                "runs": json.dumps(sorted(set(group.run))),
                "literal_sequences": json.dumps(sorted(set(group.sequence))),
                "accepted_psms": len(group),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "normalized_sequence",
            "any_appended_primary",
            "any_reference_primary",
            "reference_only_primary",
            "unknown_primary",
            "appended",
            "reference",
            "runs",
            "literal_sequences",
            "accepted_psms",
        ],
    )


def _pooled_endpoints(stages: dict, output: Path, workers: int) -> dict:
    names = {"AN\N{MINUS SIGN}": "pooled_standard", "AN+": "pooled_augmented"}
    columns = ["normalized_sequence", *PRIMARY_FLAGS]
    peptide_frames = {
        arm: pd.read_parquet(stages[name]["outputs"]["peptide_report"]["path"], columns=columns)
        for arm, name in names.items()
    }
    groups = mass_groups(set().union(*(set(frame.normalized_sequence) for frame in peptide_frames.values())), workers)
    result = {"policy": POLICY, "psm": {}, "ambiguity_groups": {}}
    for arm, name in names.items():
        counts = stages[name]["counts"]
        result["psm"][arm] = {
            "reference": counts.get("primary_reference_assignment", 0),
            "appended": counts.get("primary_appended_assignment", 0),
            "unresolved": counts.get("primary_unresolved_assignment", 0),
            "total": counts.get("accepted_psms", 0),
        }
        frame = peptide_frames[arm].merge(groups, on="normalized_sequence", validate="many_to_one")
        flags = frame.groupby("group_id")[list(PRIMARY_FLAGS)].any()
        reference, appended, unknown = (flags[column] for column in PRIMARY_FLAGS)
        result["ambiguity_groups"][arm] = {
            "reference_only": int((reference & ~appended).sum()),
            "appended_only": int((appended & ~reference).sum()),
            "shared_source": int((reference & appended).sum()),
            "any_appended": int(appended.sum()),
            "unresolved": int(unknown.sum()),
            "total": len(flags),
        }
    _record(output / "pooled_endpoints.json", result)
    groups.to_parquet(output / "pooled_sequence_groups.parquet", index=False)
    return {
        "pooled_endpoints": peptide_inputs.file_identity(output / "pooled_endpoints.json"),
        "pooled_sequence_groups": peptide_inputs.file_identity(output / "pooled_sequence_groups.parquet"),
    }


def _pooled_outputs(stages: dict, output: Path, workers: int) -> dict:
    pooled = [stages[name] for name in ("pooled_standard", "pooled_augmented")]
    _concatenate(pooled, "accepted", output / "pooled_observations.parquet", OBS_SCHEMA)
    _concatenate(pooled, "assignments", output / "pooled_assignments.parquet", ASSIGN_SCHEMA)
    _concatenate(pooled, "peptide_report", output / "pooled_peptide_reports.parquet", PEPTIDE_SCHEMA)
    columns = ["normalized_sequence", "sequence", "run", "arm", *SOURCE_FLAGS, *PRIMARY_FLAGS]
    observations = pd.read_parquet(output / "pooled_observations.parquet", columns=columns)
    cohort = _pooled_cohort(observations.loc[observations.arm.eq("augmented")])
    cohort.to_parquet(output / "pooled_cohort.parquet", index=False)
    membership = observations.groupby(["normalized_sequence", "arm"], as_index=False)[list(SOURCE_FLAGS)].any()
    membership.to_parquet(output / "pooled_membership.parquet", index=False)
    result = _pooled_endpoints(stages, output, workers)
    result.update(
        {
            name: peptide_inputs.file_identity(output / filename)
            for name, filename in (
                ("pooled_observations", "pooled_observations.parquet"),
                ("pooled_assignments", "pooled_assignments.parquet"),
                ("pooled_peptide_reports", "pooled_peptide_reports.parquet"),
                ("pooled_cohort", "pooled_cohort.parquet"),
                ("pooled_membership", "pooled_membership.parquet"),
            )
        }
    )
    return result


def _aggregate_validate(bindings: dict, producers: dict, stages: dict) -> None:
    for identity in (bindings["prepared"], *bindings["search_reports"].values(), *producers.values()):
        _validated(identity, "aggregate input after reduction")
    for name, stage in stages.items():
        for identity in stage["outputs"].values():
            _validated(identity, f"aggregate consumed report after reduction {name}")
    prepared = Path(bindings["prepared"]["path"])
    if _load(prepared)["schema"] == REFRESH_SCHEMA:
        validate_refresh_preparation(prepared.parent)


def aggregate_results(run_root: Path, output: Path | None = None, workers: int = 1, scope: str = "all") -> Path:
    """Combine every certified report into matched yields and fresh pooled inputs.

    Parameters
    ----------
    run_root : pathlib.Path
        Complete intact generation and eleven completed per-search report stages.
    output : pathlib.Path or None, optional
        New summary directory; defaults to reporting/summary.
    workers : int, optional
        Positive CPU count for exhaustive observed-sequence grouping.
    scope : str, optional
        Independent population: all, reinjection, or pooled.

    Returns
    -------
    pathlib.Path
        Completion record binding fresh results and all consumed report certificates.
    """
    if workers < 1:
        raise ValueError("Aggregate CPU worker count must be positive")
    if scope not in {"all", "reinjection", "pooled"}:
        raise ValueError("Aggregate scope must be all, reinjection, or pooled")
    started = time.monotonic()
    run_root = run_root.resolve()
    names = tuple(
        name for name in EXPECTED_SEARCHES if scope == "all" or name.startswith("pooled_") == (scope == "pooled")
    )
    stages = _validated_reports(run_root, names)
    producers = _producers()
    output = _new_output(run_root, output, "reporting/summary" if scope == "all" else f"reporting/{scope}")
    bindings = {
        "prepared": peptide_inputs.file_identity(run_root / "PREPARED.json"),
        "search_reports": {
            name: peptide_inputs.file_identity(run_root / "reporting/searches" / name / "COMPLETE.json")
            for name in names
        },
    }
    outputs = {}
    published = []
    try:
        with TemporaryDirectory(prefix="figure5-report-aggregate-") as temporary:
            work = Path(temporary)
            staged = {}
            if scope in {"all", "reinjection"}:
                staged.update(_reinjection_outputs(stages, work, workers))
            if scope in {"all", "pooled"}:
                staged.update(_pooled_outputs(stages, work, workers))
            _aggregate_validate(bindings, producers, stages)
            for label, identity in staged.items():
                source = Path(identity["path"])
                destination = output / source.name
                relations._publish(source, destination, exclusive=True)
                published.append(destination)
                outputs[label] = peptide_inputs.file_identity(destination)
        _aggregate_validate(bindings, producers, stages)
        completed = {
            "schema": RESULTS_SCHEMA,
            "status": "complete",
            "inputs": bindings,
            "outputs": outputs,
            "producers": producers,
            "policy": POLICY,
            "scope": scope,
            "qualification": _load(run_root / "PREPARED.json")["qualification"],
            "wall_seconds": time.monotonic() - started,
            "workers": workers,
        }
        relations.atomic_complete(output / "COMPLETE.json", completed, exclusive=True)
    except BaseException:
        for destination in published:
            destination.unlink(missing_ok=True)
        raise
    logger.info("Completed Figure 5 native report aggregation: {}", output)
    return output / "COMPLETE.json"


def _join_preparation(identity: dict, checks: _JoinChecks) -> dict:
    prepared = _load(checks.validate(identity, "joined preparation"))
    if prepared["schema"] == REFRESH_SCHEMA:
        return validate_refresh_preparation(Path(identity["path"]).parent)
    if prepared["schema"] != "fig5_intact_search_preparation/v1" or prepared["status"] != "complete":
        raise ValueError("Joined results require complete intact search preparations")
    names = [row["name"] for row in prepared["searches"]]
    if len(names) != len(EXPECTED_SEARCHES) or set(names) != set(EXPECTED_SEARCHES):
        raise ValueError("Joined preparation must own exactly the eleven Figure 5 search populations")
    for label in ("catalog", "common_reference", "original_preparation"):
        checks.validate(prepared[label], f"joined frozen {label}", digest=label != "common_reference")
    return prepared


def _join_producers(producers: dict, expected: dict, checks: _JoinChecks) -> None:
    if set(producers) != set(expected):
        raise ValueError("Joined certificate omits its complete reporting producer closure")
    for label, identity in producers.items():
        checks.validate(identity, f"joined producer {label}")


def _join_report_lineage(report: dict, row: dict, preparation: dict, checks: _JoinChecks) -> None:
    if _load(Path(preparation["path"]))["schema"] == REFRESH_SCHEMA:
        expected = validate_refreshed_report(Path(preparation["path"]).parent, row["name"])
        if report != expected:
            raise ValueError("Joined probability refresh differs from its certified report")
        return
    _join_native_report_lineage(report, row, preparation, checks)


def _join_native_report_lineage(report: dict, row: dict, preparation: dict, checks: _JoinChecks) -> None:
    completed = _load(checks.validate(report["inputs"]["search_complete"], "joined native search"))
    matched = _load(checks.validate(report["inputs"]["matched_complete"], "joined matched search"))
    if completed["status"] != "complete" or matched["status"] != "complete":
        raise ValueError("Joined report has an incomplete actual search")
    if (
        matched["name"] != row["name"]
        or matched["runs"] != row["runs"]
        or matched["preparation"] != preparation
        or matched["search"] != report["inputs"]["search_complete"]
        or matched["qualification"] != row["qualification"]
        or completed["inputs"] != row["frozen_inputs"]
        or report["inputs"]["source_database"] != row["database"]
        or report["inputs"]["original_parameters"] != row["native_parameters"]
    ):
        raise ValueError("Joined report differs from its original matched search ownership")
    reused = _reused_native_hits(completed)
    if reused:
        stage = Path(report["inputs"]["search_complete"]["path"]).parent
        expected = {str(Path(identity["path"]).relative_to(stage)): identity for identity in report["reports"].values()}
        if completed["reports"] != expected:
            raise ValueError("Joined report changed the confidence tables from its completed search")
    for label in REUSE_PRODUCER_INPUTS & completed["inputs"].keys():
        checks.validate(completed["inputs"][label], f"joined searched producer {label}")
    producer_labels = {"peptide_input_source": "peptide_inputs"}
    if reused:
        producer_labels.update(
            {
                "producer": "native_hit_reuse",
                "fragpipe_runtime_source": "fragpipe_runtime",
                "protein_assignment_source": "native_assignment_normalization",
                "assignment_files_producer": "assignment_files",
                "file_relations_producer": "file_relations",
            }
        )
    if any(
        not _content_equal(completed["inputs"][source], report["producers"][label])
        for source, label in producer_labels.items()
    ):
        raise ValueError("Joined report producers differ from its searched adapter or assignment definition")
    settings = matched["matched_native_settings"]
    if (
        settings["original"] != row["native_parameters"]
        or settings["executed"] != report["inputs"]["native_parameters"]
        or settings["executed"] != completed["outputs"]["parameters"]
        or settings["equal_except"] != ["database_name", "num_threads"]
    ):
        raise ValueError("Joined report changes the matched native chemical definition")
    _native_settings(
        checks.validate(settings["original"], "joined original chemistry"),
        checks.validate(settings["executed"], "joined executed chemistry"),
    )


def _join_report_ownership(report: dict, row: dict, prepared: dict, completed: dict, checks: _JoinChecks) -> None:
    if (report["schema"], report["status"], report["search_name"]) != (REPORT_SCHEMA, "complete", row["name"]):
        raise ValueError("Joined report is incomplete or has incorrect population ownership")
    if report["inputs"]["prepared"] != completed["inputs"]["prepared"] or report["policy"] != POLICY:
        raise ValueError("Joined report stages use different preparation or endpoint definitions")
    if prepared["schema"] == REFRESH_SCHEMA:
        historical = _load(checks.validate(prepared["historical_reports"][row["name"]], "joined historical report"))
        expected_inputs = historical["search_inputs"]
    else:
        expected_inputs = row["frozen_inputs"]
    if (
        report["qualification"] != prepared["qualification"]
        or report["run_stems"] != row["run_stems"]
        or report["settings"] != row["settings"]
        or report["search_inputs"] != expected_inputs
    ):
        raise ValueError("Joined report changes its frozen scientific population")
    _join_producers(report["producers"], completed["producers"], checks)
    if any(
        not _content_equal(identity, completed["producers"][label]) for label, identity in report["producers"].items()
    ):
        raise ValueError("Joined scope was aggregated with different report producers")


def _join_reports(completed: dict, prepared: dict, checks: _JoinChecks) -> dict[str, dict]:
    scope = completed["scope"]
    names = tuple(name for name in EXPECTED_SEARCHES if name.startswith("pooled_") == (scope == "pooled"))
    bindings = completed["inputs"]["search_reports"]
    if set(bindings) != set(names):
        raise ValueError("Joined scope does not contain its exact owned search populations")
    root = Path(completed["inputs"]["prepared"]["path"]).parent
    rows = {row["name"]: row for row in prepared["searches"]}
    stages = {}
    for name in names:
        path = checks.validate(bindings[name], f"joined report {name}")
        if path != root / "reporting/searches" / name / "COMPLETE.json":
            raise ValueError("Joined report points outside its original generation workspace")
        report = _load(path)
        row = rows[name]
        _join_report_ownership(report, row, prepared, completed, checks)
        if prepared["schema"] == REFRESH_SCHEMA:
            if report != _validate_refreshed_report(root, name, prepared, checks):
                raise ValueError("Joined probability refresh differs from its certified report")
            stages[name] = report
            continue
        for section in ("inputs", "outputs", "reports"):
            for label, identity in report[section].items():
                checks.validate(
                    identity,
                    f"joined {name} {section} {label}",
                    digest=(section, label) != ("inputs", "source_database"),
                )
        _join_report_lineage(report, row, completed["inputs"]["prepared"], checks)
        stages[name] = report
    return stages


def _join_scope(directory: Path, scope: str, checks: _JoinChecks, producers: dict) -> _JoinedScope:
    identity = peptide_inputs.file_identity(directory / "COMPLETE.json")
    completed = _load(checks.validate(identity, f"joined {scope} aggregate"))
    if (completed["schema"], completed["status"], completed["scope"]) != (RESULTS_SCHEMA, "complete", scope):
        raise ValueError("Joined results require separate complete reinjection and pooled aggregates")
    if completed["policy"] != POLICY or set(completed["outputs"]) != SCOPED_OUTPUTS[scope]:
        raise ValueError("Joined aggregate has different endpoint definitions or incomplete scoped outputs")
    prepared = _join_preparation(completed["inputs"]["prepared"], checks)
    root = Path(completed["inputs"]["prepared"]["path"]).parent
    if not directory.is_relative_to(root / "reporting") or completed["qualification"] != prepared["qualification"]:
        raise ValueError("Joined aggregate differs from its original generation or qualification")
    _join_producers(completed["producers"], producers, checks)
    for label, output in completed["outputs"].items():
        if not checks.validate(output, f"joined {scope} {label}").is_relative_to(directory):
            raise ValueError("Joined aggregate relabels artifacts from another scientific workspace")
    reports = _join_reports(completed, prepared, checks)
    observations = pq.ParquetFile(completed["outputs"][f"{scope}_observations"]["path"])
    if observations.schema_arrow != OBS_SCHEMA or observations.metadata.num_rows != sum(
        report["counts"]["accepted_psms"] for report in reports.values()
    ):
        raise ValueError("Joined aggregate observations differ from its accepted report census")
    return _JoinedScope(identity, completed, prepared)


def _join_scientific_inputs(first: dict, second: dict) -> None:
    original = {key: value for key, value in first["frozen_inputs"].items() if key not in REUSE_PRODUCER_INPUTS}
    selected = {key: value for key, value in second["frozen_inputs"].items() if key not in REUSE_PRODUCER_INPUTS}
    if set(original) != set(selected) or any(
        not _content_equal(value, selected[key]) for key, value in original.items()
    ):
        raise ValueError("Joined preparations changed acquisition, scorer or source input identities")
    acquisitions = {Path(value["path"]).stem for key, value in selected.items() if key.startswith("acquisition_")}
    if acquisitions != set(second["run_stems"]) or len(acquisitions) != second["runs"]:
        raise ValueError("Joined preparation has an incomplete acquisition population")


def _join_scientific_row(first: dict, second: dict, checks: _JoinChecks) -> None:
    for label in ("runs", "run_stems", "rescoring_population", "qualification", "originals"):
        if first[label] != second[label]:
            raise ValueError(f"Joined preparations changed the frozen scientific {label}")
    for label in ("database", "native_parameters"):
        if not _content_equal(first[label], second[label]):
            raise ValueError(f"Joined preparations changed the frozen scientific {label}")
    workflows = [dict(row["settings"]) for row in (first, second)]
    for workflow in workflows:
        workflow.pop("database.db-path")
        if "msfragger.num_threads" in workflow:
            workflow.pop("msfragger.num_threads")
    if workflows[0] != workflows[1]:
        raise ValueError("Joined preparations changed native chemistry, rescoring or acceptance settings")
    _native_settings(
        checks.validate(first["native_parameters"], "joined original native parameters"),
        checks.validate(second["native_parameters"], "joined selected native parameters"),
    )
    _join_scientific_inputs(first, second)


def _join_scientific_preparations(first: dict, second: dict, checks: _JoinChecks) -> None:
    if first["qualification"] != second["qualification"]:
        raise ValueError("Joined preparations have different historical screening qualification")
    for label in ("catalog", "common_reference", "original_preparation"):
        if not _content_equal(first[label], second[label]):
            raise ValueError(f"Joined preparations have different frozen {label}")
    if first["historical_acquisitions"] != second["historical_acquisitions"]:
        raise ValueError("Joined preparations have different original historical acquisitions")
    rows = {row["name"]: row for row in first["searches"]}
    for row in second["searches"]:
        _join_scientific_row(rows[row["name"]], row, checks)


def join_results(
    run_root: Path,
    reinjection_root: Path,
    pooled_root: Path,
    output: Path | None = None,
) -> Path:
    """Bind independently completed search populations without copying artifacts.

    Parameters
    ----------
    run_root : pathlib.Path
        New pooled generation owning the publication summary workspace.
    reinjection_root, pooled_root : pathlib.Path
        Completed nine-population reinjection and two-population pooled aggregates.
    output : pathlib.Path or None, optional
        New certificate directory; defaults to reporting/summary beneath run_root.

    Returns
    -------
    pathlib.Path
        Summary completion binding both original producer and preparation lineages.

    Notes
    -----
    Certificates, tables and producer files receive byte-identity validation.
    Frozen reference/database FASTAs are bound by the original certificates and
    receive metadata checks because their sequence bodies are not read by the join.
    """
    started = time.monotonic()
    run_root = run_root.resolve()
    checks = _JoinChecks({})
    producers = _producers()
    selected = peptide_inputs.file_identity(run_root / "PREPARED.json")
    _join_preparation(selected, checks)
    scopes = {
        "reinjection": _join_scope(reinjection_root.resolve(), "reinjection", checks, producers),
        "pooled": _join_scope(pooled_root.resolve(), "pooled", checks, producers),
    }
    pooled, reinjection = scopes["pooled"], scopes["reinjection"]
    if pooled.completed["inputs"]["prepared"] != selected:
        raise ValueError("Joined summary must belong to the selected pooled preparation")
    _join_scientific_preparations(reinjection.prepared, pooled.prepared, checks)
    outputs = {label: identity for source in scopes.values() for label, identity in source.completed["outputs"].items()}
    if len(outputs) != sum(len(source.completed["outputs"]) for source in scopes.values()):
        raise ValueError("Joined scopes repeat scientific output names")
    for path, identity in list(checks.identities.items()):
        checks.validate(identity, f"joined stable input {path}", digest=path in checks.digests)
    for identity in producers.values():
        checks.validate(identity, "joined result producer")
    output = _new_output(run_root, output, "reporting/summary")
    completed = {
        "schema": RESULTS_SCHEMA,
        "status": "complete",
        "scope": "all",
        "execution": "independent_scope_join",
        "inputs": {
            "prepared": selected,
            "preparations": {scope: source.completed["inputs"]["prepared"] for scope, source in scopes.items()},
            "source_aggregates": {scope: source.identity for scope, source in scopes.items()},
            "search_reports": {
                name: identity
                for source in scopes.values()
                for name, identity in source.completed["inputs"]["search_reports"].items()
            },
        },
        "outputs": outputs,
        "producers": producers,
        "policy": POLICY,
        "qualification": pooled.prepared["qualification"],
        "scientific_recomputation": False,
        "input_verification": {
            "reporting_artifacts": "byte-validated certificates, tables and producer files",
            "frozen_search_fastas": "authenticated source certificate identities and size/mtime; sequence bodies not reread",
            "acquisitions_and_native_caches": "authenticated source certificate identities; not reread",
        },
        "wall_seconds": time.monotonic() - started,
    }
    _record(output / "COMPLETE.json", completed)
    logger.info("Joined complete Figure 5 reinjection and pooled results without scientific recomputation")
    return output / "COMPLETE.json"


@app.command("refresh-prepare")
def refresh_prepare_cli(
    source_summary: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    run_root: Annotated[Path, typer.Option()],
) -> None:
    """Bind a new reporting generation to the original published search receipts."""
    typer.echo(prepare_refresh(source_summary, run_root))


@app.command("refresh")
def refresh_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    search: Annotated[str, typer.Option()],
) -> None:
    """Refresh one historical accepted report with the inclusive probability policy."""
    typer.echo(refresh_search(run_root, search))


@app.command("prepare")
def prepare_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    search: Annotated[str, typer.Option()],
    output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Prepare one report from a completed intact native search."""
    typer.echo(prepare_search(run_root, search, output))


@app.command("aggregate")
def aggregate_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path | None, typer.Option()] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    scope: Annotated[str, typer.Option(help="all, reinjection, or pooled")] = "all",
) -> None:
    """Aggregate all completed reports and their explicit endpoint populations."""
    typer.echo(aggregate_results(run_root, output, workers, scope))


@app.command("join-results")
def join_results_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    reinjection_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    pooled_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Join independently certified scopes into a producer-bound Figure 5 summary."""
    typer.echo(join_results(run_root, reinjection_root, pooled_root, output))


if __name__ == "__main__":
    app()
