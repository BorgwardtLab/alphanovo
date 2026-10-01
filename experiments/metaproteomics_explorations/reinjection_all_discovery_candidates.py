"""Reuse immutable physical screens for honestly labelled all-injection discovery."""

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_crossfit as crossfit
from experiments.metaproteomics_explorations import reinjection_screen_workflow as screening
from experiments.metaproteomics_explorations import reinjection_search_space as search_space
from experiments.metaproteomics_explorations.reinjection_provenance import validate_screen_proof
from experiments.metaproteomics_explorations.reinjection_runtime import validate_search_runtime
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)
CONDITION = "all_injection_discovery"
OBSERVATION_COLUMNS = [
    "prediction_row",
    "run",
    "candidate_id",
    "spec_idx",
    "sequence",
    "modified_sequence",
    "precursor_mz",
    "charge",
    "mzml_path",
    "normalized_sequence",
    "score",
    "resolved_positions",
    "fold",
    "observation_id",
]
STATUS_COLUMNS = [
    "run",
    "prediction_row",
    "candidate_id",
    "observation_id",
    "fold",
    "scan",
    "status",
    "reason",
    "package_status",
    "chemical_domain_exhausted",
]
STATES = {"complete_hit", "complete_no_hit", "invalid"}


def _isolate(root: Path, source_root: Path) -> tuple[Path, Path]:
    root, source_root = root.resolve(), source_root.resolve()
    _require(
        root != source_root and source_root not in root.parents and (root not in source_root.parents),
        "All-injection discovery requires a separate, non-overlapping root",
    )
    stage = root / "database"
    _require(stage.resolve() == stage, "Database stage must not be a symlink into another workspace")
    return root, source_root


def _bound_output(value: dict, stage: Path, name: str) -> None:
    if Path(value["path"]).resolve() != (stage / name).resolve() or not Path(value["path"]).resolve().is_relative_to(
        stage.resolve()
    ):
        raise ValueError(f"Artifact is outside its declared stage: {stage / name}")
    crossfit.validate(value)


def _screen_reuse(root: Path, source_root: Path, *, publish: bool = False) -> tuple[dict, dict]:
    """Keep historical evidence intact while validating the required scientific scope."""
    original_id = crossfit.identity(source_root / "provenance/SCREEN_VALIDATION.json")
    original = crossfit.load(Path(original_id["path"]))
    unchanged, omitted = [], []
    for historical in original["producers"]:
        current = crossfit.identity(Path(historical["path"]))
        if current == historical:
            unchanged.append(historical)
        else:
            omitted.append({"historical": historical, "current": current})
    derived = original | {
        "producers": unchanged,
        "reuse_scope": {
            "original_validation": original_id,
            "omitted_historical_producers": omitted,
            "purpose": "Reuse completed observations; no rerun or certification of omitted report producers",
        },
    }
    view = root / "provenance/screen_reuse"
    marker = view / "provenance/SCREEN_VALIDATION.json"
    if publish and not marker.exists():
        crossfit.record(marker, derived)
    _require(crossfit.load(marker) == derived, "Historical screening reuse scope or producer identities changed")
    # The original validator rejects omission of ANY required scientific producer,
    # then validates current definitions, native chemistry and all oracle evidence.
    validated = validate_screen_proof(view)
    audit = {
        "status": "complete",
        "source_validation": original_id,
        "required_scientific_validation": validated,
        "omitted_nonrequired_historical_producers": omitted,
        "scope": "Completed-screen reuse only; original proof and observations remain immutable",
        "producer": crossfit.identity(Path(__file__)),
    }
    audit_path = root / "provenance/SCREEN_REUSE.json"
    if publish and not audit_path.exists():
        crossfit.record(audit_path, audit)
    _require(crossfit.load(audit_path) == audit, "Screen reuse audit differs from its validated scientific scope")
    return original_id, crossfit.identity(audit_path)


def _source(source_root: Path, root: Path, *, publish_reuse: bool = False) -> tuple[dict, dict, dict, dict]:
    """Validate frozen science and immutable completed projection provenance."""
    inputs = crossfit.frozen(source_root)
    preflight = crossfit.identity(source_root / "preflight/COMPLETE.json")
    proof, reuse = _screen_reuse(root, source_root, publish=publish_reuse)
    runtime = validate_search_runtime(source_root)
    policy = search_space._policy(source_root)
    _require(
        policy["preflight"] == preflight
        and policy["runtime"] == runtime
        and (policy["settings"] == inputs["settings"]),
        "Common reference construction belongs to another scientific freeze",
    )
    runs = [row["run"] for row in inputs["runs"]]
    _require(
        len(runs) == 12 and len(set(runs)) == 12 and (set(inputs["folds"]) == {"A", "B", "C"}),
        "Expected the frozen twelve acquisitions and three original folds",
    )
    for run in runs:
        _require(
            sum(run in fold["discovery"] for fold in inputs["folds"].values()) == 2,
            "Each physical acquisition requires exactly two discovery owners",
        )
    settings = asdict(screening.settings(inputs))
    discoveries, screens, identities = {}, {}, {}
    partitions = None
    for fold in ("A", "B", "C"):
        discovery_stage, screen_stage = source_root / "discovery" / fold, source_root / "screen" / fold
        discovery_id = crossfit.identity(discovery_stage / "COMPLETE.json")
        discovery = crossfit.load(Path(discovery_id["path"]))
        screen_id = crossfit.identity(screen_stage / "COMPLETE.json")
        screen = crossfit.load(Path(screen_id["path"]))
        expected_runs = sorted(inputs["folds"][fold]["discovery"])
        if (
            discovery["fold"] != fold
            or discovery["binding"]["fold"] != fold
            or discovery["binding"]["preflight"] != preflight
            or discovery["discovery_runs"] != expected_runs
            or len(expected_runs) != 8
        ):
            raise ValueError(f"Discovery {fold} has foreign freeze, ownership or coverage")
        expected_binding = {
            "preflight": preflight,
            "discovery": discovery_id,
            "validation": proof,
            "partitions": screen["partitions"],
        }
        if (
            screen["binding"] != expected_binding
            or screen["preflight"] != preflight
            or screen["discovery"] != discovery_id
            or screen["validation"] != proof
            or screen["reference"] != inputs["basis"]
            or screen["settings"] != settings
        ):
            raise ValueError(f"Screen {fold} has changed scientific provenance")
        _require(
            partitions is None or screen["partitions"] == partitions,
            "Fold projections do not share identical physical screening blocks",
        )
        partitions = screen["partitions"]
        _require(
            set(discovery["outputs"]) == {"observations", "candidates"} and set(screen["outputs"]) == {"observations"},
            "Unexpected discovery or screen output contract",
        )
        for name, value in discovery["outputs"].items():
            _bound_output(value, discovery_stage, f"{name}.parquet")
        _bound_output(screen["outputs"]["observations"], screen_stage, "observations.parquet")
        discoveries[fold], screens[fold] = discovery, screen
        identities[fold] = {"discovery": discovery_id, "screen": screen_id}
    owner_id = crossfit.identity(source_root / "screen/owners/COMPLETE.json")
    owners = crossfit.load(Path(owner_id["path"]))
    index_id = crossfit.identity(source_root / "screen/index/COMPLETE.json")
    _require(
        owners["binding"]["preflight"] == preflight
        and owners["binding"]["discoveries"] == {fold: item["discovery"] for fold, item in identities.items()}
        and (owners["coverage"]["binding"] == owners["binding"])
        and (len(partitions) == owners["coverage"]["blocks"]),
        "Projected physical-owner cohort or block coverage changed",
    )
    covered = 0
    for block, marker in enumerate(partitions):
        _bound_output(marker, source_root / "screen/blocks" / f"{block:06d}", "COMPLETE.json")
        completed = crossfit.load(Path(marker["path"]))
        binding = completed["binding"]
        _require(
            not any(
                (
                    binding[key] != expected
                    for key, expected in {
                        "preflight": preflight,
                        "validation": proof,
                        "owners": owner_id,
                        "index": index_id,
                        "block": block,
                        "settings": settings,
                    }.items()
                )
            ),
            "Physical screening block belongs to another cohort or science",
        )
        expected_count = min(owners["binding"]["block_size"], owners["coverage"]["owners"] - covered)
        _require(
            completed["observations"] == expected_count
            and set(completed["states"]).issubset(STATES)
            and (sum(completed["states"].values()) == expected_count)
            and (completed["resources"]["domain_exhausted"] is True),
            "Physical screening block is incomplete",
        )
        _bound_output(completed["outputs"]["observations"], Path(marker["path"]).parent, "observations.parquet")
        covered += expected_count
    _require(covered == owners["coverage"]["owners"], "Physical screening blocks do not cover the cohort")
    # Historical orchestration producer identities remain execution facts in these
    # manifests. Current scientific code is checked by frozen() and screen proof,
    # not by requiring overwritten historical orchestration paths to stay current.
    binding = {
        "condition": CONDITION,
        "source_root": str(source_root),
        "source_preflight": preflight,
        "runtime": runtime,
        "source_reference_component": crossfit.identity(source_root / search_space.REFERENCE_COMPONENT),
        "screen_validation": proof,
        "source_folds": identities,
        "source_owners": owner_id,
        "screen_reuse": reuse,
        "source_index": index_id,
        "physical_observations": covered,
        "settings": inputs["settings"],
        "producer": crossfit.identity(Path(__file__)),
        "construction_producer": crossfit.identity(Path(search_space.__file__)),
    }
    return inputs, binding, discoveries, screens


def _union(inputs: dict, discoveries: dict, screens: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Project scalar evidence only; leave potentially huge witnesses in their source files."""
    observations, statuses = {}, {}
    for fold in ("A", "B", "C"):
        obs = pd.read_parquet(discoveries[fold]["outputs"]["observations"]["path"], columns=OBSERVATION_COLUMNS)
        status = pd.read_parquet(screens[fold]["outputs"]["observations"]["path"], columns=STATUS_COLUMNS)
        expected_runs = set(inputs["folds"][fold]["discovery"])
        _require(
            len(obs) == discoveries[fold]["observations"]
            and obs["fold"].eq(fold).all()
            and set(obs["run"]).issubset(expected_runs)
            and status["fold"].eq(fold).all()
            and status["status"].isin(STATES).all()
            and (status["status"].value_counts().to_dict() == screens[fold]["states"]),
            "Discovery or screening rows disagree with completed coverage",
        )
        crossfit.retain_candidates(obs, status)
        projected = screening.project_shared_results(obs, status)
        actual = status.sort_values(["run", "prediction_row"]).reset_index(drop=True)
        projected = projected[STATUS_COLUMNS].sort_values(["run", "prediction_row"]).reset_index(drop=True)
        _require(
            bool(actual.equals(projected)), "Screen scalar evidence does not project to exact physical predictions"
        )
        observations[fold], statuses[fold] = obs, status
    return _merge_physical(inputs, observations, statuses)


def _merge_physical(
    inputs: dict, observations: dict[str, pd.DataFrame], statuses: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Merge two exact discovery owners once, then apply global conservative retention.

    Parameters
    ----------
    inputs : dict
        Frozen acquisition rows and original discovery fold memberships.
    observations : dict of pandas.DataFrame
        Scalar discovery evidence indexed by A, B and C.
    statuses : dict of pandas.DataFrame
        Scalar screening evidence indexed by the same original folds.

    Returns
    -------
    tuple
        All-owned observations, statuses, complete retention table and state audit.
    """
    _require(
        set(observations) == {"A", "B", "C"} and set(statuses) == set(observations),
        "Expected all three original discovery and screen projections",
    )
    for fold, fold_observations in observations.items():
        allowed = set(inputs["folds"][fold]["discovery"])
        _require(
            fold_observations["fold"].eq(fold).all()
            and statuses[fold]["fold"].eq(fold).all()
            and set(fold_observations["run"]).issubset(allowed)
            and statuses[fold]["status"].isin(STATES).all(),
            "Foreign fold, acquisition or incomplete evidence",
        )
        crossfit.retain_candidates(fold_observations, statuses[fold])
    merged_observations, merged_statuses, per_run = [], [], {}
    for owner in inputs["runs"]:
        run = owner["run"]
        folds = [fold for fold in ("A", "B", "C") if run in inputs["folds"][fold]["discovery"]]
        frames = [observations[fold].loc[observations[fold]["run"].eq(run)] for fold in folds]
        canonical = screening.shared_observations(frames, run).copy()
        scientific_columns = [name for name in OBSERVATION_COLUMNS if name not in {"fold", "observation_id"}]
        left, right = [frame.sort_values("prediction_row").reset_index(drop=True) for frame in frames]
        _require(
            bool(left[scientific_columns].equals(right[scientific_columns])),
            "Duplicate discovery owners have conflicting scientific payloads",
        )
        _require(
            canonical["mzml_path"].eq(owner["mzml"]["path"]).all()
            and canonical["sequence"].map(normalize_peptide_sequence).eq(canonical["normalized_sequence"]).all()
            and canonical["normalized_sequence"]
            .map(lambda value: hashlib.sha256(value.encode()).hexdigest())
            .eq(canonical["candidate_id"])
            .all(),
            "Physical observation changed acquisition or scientific sequence identity",
        )
        pairs = [
            statuses[fold].loc[statuses[fold]["run"].eq(run)].sort_values("prediction_row").reset_index(drop=True)
            for fold in folds
        ]
        status_columns = [name for name in STATUS_COLUMNS if name not in {"fold", "observation_id"}]
        _require(
            bool(pairs[0][status_columns].equals(pairs[1][status_columns])),
            "Two discovery owners disagree about physical screening evidence",
        )
        canonical["source_discovery_folds"] = ",".join(folds)
        canonical["fold"] = "all"
        canonical["observation_id"] = "all:" + canonical["run"] + ":" + canonical["prediction_row"].astype(str)
        canonical["condition"] = CONDITION
        status = screening.project_shared_results(canonical, pairs[0])
        status["condition"] = CONDITION
        merged_observations.append(canonical)
        merged_statuses.append(status)
        per_run[run] = {
            "observations": len(canonical),
            "source_discovery_folds": folds,
            "states": status["status"].value_counts().to_dict(),
        }
    observations = pd.concat(merged_observations, ignore_index=True)
    statuses = pd.concat(merged_statuses, ignore_index=True)
    _require(
        not observations.duplicated(["run", "prediction_row"]).any(),
        "Physical predictions were not merged exactly once",
    )
    retained = crossfit.retain_candidates(observations, statuses)
    retained["sequence"] = retained["normalized_sequence"]
    retained["protein_id"] = ""
    retained.loc[retained["retained"], "protein_id"] = [
        f"a|alphanovo_all_{number}|alphanovo_all_{number}" for number in range(1, int(retained["retained"].sum()) + 1)
    ]
    audit = {
        "physical_observations": len(observations),
        "source_observations": 2 * len(observations),
        "states": statuses["status"].value_counts().to_dict(),
        "runs": per_run,
        "eligible_candidates": len(retained),
        "retained_candidates": int(retained["retained"].sum()),
        "excluded_candidates": int((~retained["retained"]).sum()),
        "candidate_status_sets": retained["status_set"].value_counts().to_dict(),
        "witness_storage": "immutable source screen and physical-block artifacts; scalar projection only",
    }
    return observations, statuses, retained, audit


def _validate_completed(value: dict, root: Path, inputs: dict, binding: dict) -> None:
    stage = root / "database"
    _require(
        value["status"] == "complete"
        and value["condition"] == CONDITION
        and (value["source_root"] == binding["source_root"])
        and (value["binding"] == binding)
        and (value["discovery_runs"] == sorted(row["run"] for row in inputs["runs"]))
        and (value["settings"] == inputs["settings"])
        and (value["policy"] == search_space.POLICY),
        "All-injection database manifest changed scientific identity",
    )
    paths = {
        "fasta": "verification/fasta/uhgp90.faa",
        "decoys": "verification/fasta/matched_target_decoy.faa",
        "candidates": "candidates.parquet",
        "searchable_products": "searchable_products.parquet",
    }
    _require(
        set(value["outputs"]) == set(paths)
        and set(value["audit_outputs"]) == {"observations", "statuses", "retention"},
        "All-injection database output contract changed",
    )
    for name, relative in paths.items():
        _bound_output(value["outputs"][name], stage, relative)
    for name, item in value["audit_outputs"].items():
        _bound_output(item, stage, f"{name}.parquet")
    construction, audit = value["construction"], value["audit"]
    _require(
        construction["reference_component_unchanged"] is True
        and construction["search_reuse"] is False
        and (construction["boundary_offset"] == len(search_space.BOUNDARY))
        and (construction["eligible_candidates"] == audit["eligible_candidates"])
        and (construction["retained_candidates"] == audit["retained_candidates"])
        and (construction["additions"]["targets"] == audit["retained_candidates"])
        and (construction["additions"]["decoys"] == audit["retained_candidates"])
        and (not audit["retained_candidates"] < 1)
        and (audit["physical_observations"] == binding["physical_observations"]),
        "Measured construction or complete physical coverage is inconsistent",
    )
    for name in (
        "native_adapter",
        "adapter_jar",
        "native_forms",
        "native_parameters",
        "encoded_additions",
        "unencoded_decoys",
    ):
        crossfit.validate(construction[name])
    _require(
        construction["native_adapter"] == crossfit.identity(search_space.NATIVE_ADAPTER),
        "Native construction adapter changed",
    )
    policy = search_space._policy(Path(binding["source_root"]))
    parameters = search_space._parameters(Path(construction["native_parameters"]["path"]))
    expected_parameters = dict(policy["engine_parameters"])
    expected_parameters.update(
        database_name=construction["encoded_additions"]["path"], num_threads=parameters["num_threads"]
    )
    runtime = crossfit.load(Path(binding["runtime"]["path"]))
    expected_command = [
        runtime["tools"]["java"]["path"],
        "-Xmx4G",
        "-jar",
        construction["adapter_jar"]["path"],
        "--export-forms",
        construction["native_parameters"]["path"],
        construction["native_forms"]["path"],
    ]
    _require(
        parameters == expected_parameters
        and (not int(parameters["num_threads"]) < 1)
        and (construction["native_command"] == expected_command),
        "Intact construction changed frozen reference parameters or runtime",
    )
    observations = pd.read_parquet(value["audit_outputs"]["observations"]["path"])
    statuses = pd.read_parquet(value["audit_outputs"]["statuses"]["path"])
    expected = crossfit.retain_candidates(observations, statuses)
    retained = pd.read_parquet(value["audit_outputs"]["retention"]["path"])
    candidates = pd.read_parquet(value["outputs"]["candidates"]["path"])
    _require(
        bool(candidates.full_length_searchable.equals(candidates.has_searchable_product)),
        "AlphaNovo searchability must require intact parent forms",
    )
    _require(
        retained[expected.columns].equals(expected)
        and candidates[retained.columns].equals(retained)
        and (len(observations) == audit["physical_observations"])
        and (len(expected) == audit["eligible_candidates"])
        and (int(expected["retained"].sum()) == audit["retained_candidates"])
        and (int((~expected["retained"]).sum()) == audit["excluded_candidates"])
        and (expected["status_set"].value_counts().to_dict() == audit["candidate_status_sets"])
        and (not observations.duplicated(["run", "prediction_row"]).any())
        and observations["fold"].eq("all").all()
        and observations["condition"].eq(CONDITION).all()
        and (statuses["status"].value_counts().to_dict() == audit["states"]),
        "Published observations, global retention and encoded candidate table disagree",
    )


def build(root: Path, source_root: Path) -> dict:
    """Construct an isolated all-twelve candidate database from complete observations.

    Parameters
    ----------
    root : Path
        New comparison root, never inside the original experiment.
    source_root : Path
        Read-only original experiment with completed physical screening projections.

    Returns
    -------
    dict
        Published database completion, including excluded candidates and audit identities.
    """
    root, source_root = _isolate(root, source_root)
    stage = root / "database"
    if (stage / "COMPLETE.json").exists():
        return validate_database(root, source_root)
    if stage.exists() and any(stage.iterdir()):
        raise FileExistsError("Refuse to overwrite an incomplete all-injection database stage")
    inputs, binding, discoveries, screens = _source(source_root, root, publish_reuse=True)
    observations, statuses, retained, audit = _union(inputs, discoveries, screens)
    _require(
        audit["physical_observations"] == binding["physical_observations"],
        "All-injection observation union differs from the completed physical cohort",
    )
    stage.mkdir(parents=True, exist_ok=True)
    crossfit.record(stage / "STARTED.json", {"binding": binding})
    for name, table in (("observations", observations), ("statuses", statuses), ("retention", retained)):
        table.to_parquet(stage / f"{name}.parquet", index=False)
    outputs, construction = search_space.build_additions(source_root, stage, "all", retained)
    value = {
        "status": "complete",
        "condition": CONDITION,
        "source_root": str(source_root),
        "discovery_runs": sorted(row["run"] for row in inputs["runs"]),
        "settings": inputs["settings"],
        "policy": search_space.POLICY,
        "binding": binding,
        "outputs": outputs,
        "construction": construction,
        "audit": audit,
        "audit_outputs": {
            name: crossfit.identity(stage / f"{name}.parquet") for name in ("observations", "statuses", "retention")
        },
    }
    # No publish_construction(source_root, ...): source experiments are immutable.
    current_inputs, current_binding, _, _ = _source(source_root, root)
    _validate_completed(value, root, current_inputs, current_binding)
    crossfit.record(stage / "COMPLETE.json", value)
    return value


def validate_database(root: Path, source_root: Path) -> dict:
    """Validate the isolated manifest, output bytes, frozen runtime and native science.

    Parameters
    ----------
    root : Path
        Comparison root containing the completed database stage.
    source_root : Path
        Original read-only experiment to which all scientific inputs remain bound.

    Returns
    -------
    dict
        Validated completion manifest. This function writes no files.
    """
    root, source_root = _isolate(root, source_root)
    inputs, binding, _, _ = _source(source_root, root)
    value = crossfit.load(root / "database/COMPLETE.json")
    _validate_completed(value, root, inputs, binding)
    return value


@app.command("build")
def build_command(root: Annotated[Path, typer.Option()], source_root: Annotated[Path, typer.Option()]) -> None:
    """Build all-injection candidates without mutating any original experiment stage."""
    value = build(root, source_root)
    typer.echo(f"{CONDITION}: {value['audit']['retained_candidates']} retained candidates")


if __name__ == "__main__":
    app()
