"""Provenance-bound identification-yield comparison, without spectral absence claims."""

import json
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_results as results
from experiments.metaproteomics_explorations import reinjection_screen_workflow as screening
from experiments.metaproteomics_explorations import reinjection_search_space as search_space
from experiments.metaproteomics_explorations.pooled_comparison import _validated_manifest
from experiments.metaproteomics_explorations.reinjection_all_discovery_candidates import validate_database
from experiments.metaproteomics_explorations.reinjection_crossfit import ACCEPTANCE, validate_folds
from experiments.metaproteomics_explorations.reinjection_runtime import validate_search_runtime
from experiments.metaproteomics_explorations.validation import require as _require
from scripts.dda_search import peptide_inputs

app = typer.Typer(no_args_is_help=True, add_completion=False)
CONDITION = "all_injection_discovery"
CONDITIONS = {"standard": "baseline", "augmented": "heldout_augmented", CONDITION: CONDITION}
PROJECTED_COLUMNS = [
    "observation_id",
    "fold",
    "arm",
    "run",
    "scan",
    "charge",
    "sequence",
    "normalized_sequence",
    "accepted",
    "target",
    "psm_report_member",
    "peptide_pass",
    "ion_pass",
    "appended_assignment",
    "reference_assignment",
    "unresolved_assignment",
    "unresolved_protein_ids",
    "protein_ids",
    "mapped_proteins_complete",
    "primary_protein",
]
LIMITS = [
    "Identification yield only; no new exhaustive spectral negative, absence, or recovery assessment.",
    "All-injection discovery uses evaluation injections for candidate discovery; it is not held-out discovery.",
    "All-injection discovery is not a guaranteed upper bound: competition and rescoring can reduce yield.",
    "Ratios describe identification yield, not accuracy, sensitivity, or subset-specific FDR.",
    "Nominal global 1% PSM, ion, and peptide filters do not establish 1% FDR among additions.",
    "Twelve technical acquisitions of one digest; folds are descriptive, not independent biological replicates.",
    "Fold peptide sets are unions across their exact four acquisitions, never sums of run counts.",
    "Source attribution uses reported accession assignments, not exhaustive biological sequence mapping.",
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _identity_at(value: dict, path: Path, label: str) -> None:
    if Path(value["path"]).resolve() != path.resolve():
        raise ValueError(f"{label}: identity belongs to another path")
    dda._validate_file_identity(value, label)


def _fasta_accessions(identity: dict) -> set[str]:
    dda._validate_file_identity(identity, "source attribution FASTA")
    accessions = set()
    for header, _ in dda._read_fasta_entries(Path(identity["path"])):
        accession = header.split()[0]
        _require(
            accession not in accessions and (not accession.startswith(dda.DECOY_PREFIX)),
            "Target FASTA contains duplicate or decoy accessions",
        )
        accessions.add(accession)
    return accessions


def _validate_batch(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    path: Path,
    preflight: dict,
    preflight_identity: dict,
    runtime: dict,
    database_path: Path,
    database: dict,
    reference_policy: dict,
    fold: str,
    arm: str,
) -> tuple[dict, dict]:
    batch = _load(path)
    new = arm == CONDITION
    runs = preflight["folds"][fold]["heldout"]
    if batch["fold"] != fold or batch["heldout_runs"] != runs or batch["settings"] != preflight["settings"]:
        raise ValueError(f"Unmatched search batch {path}")
    ownership = "condition" if new else "arm"
    preflight_key = "source_preflight" if new else "inputs"
    if batch[ownership] != arm or (new and batch["status"] != "complete"):
        raise ValueError(f"Incomplete or incorrect condition {path}")
    _require(
        batch["runtime"] == runtime and batch[preflight_key] == preflight_identity,
        "Search changed runtime or source preflight",
    )
    _identity_at(batch["database"], database_path, "executed database")
    binding = {
        "source_preflight" if new else "preflight": preflight_identity,
        "database": batch["database"],
        "runtime": runtime,
        "fold": fold,
        ownership: arm,
    }
    if new:
        binding.update(heldout_runs=runs, settings=preflight["settings"])
    _require(
        not any((batch["binding"][key] != value for key, value in binding.items())),
        "Search completion and launch binding disagree",
    )
    launch_path = path.parent / "LAUNCH.json"
    launch = _load(launch_path)
    _require(
        launch["binding"] == batch["binding"] and launch["command"] == batch["command"],
        "Completed search differs from its recorded launch",
    )
    for key in ("runtime", preflight_key, "workflow", "manifest"):
        dda._validate_file_identity(batch[key], f"search {key}")
    for key in ("workflow", "manifest"):
        _require(
            bool(Path(batch[key]["path"]).resolve().is_relative_to(path.parent)),
            "Executed workflow or manifest belongs to another batch",
        )
    search_database = database["outputs"]["decoys"]
    if new or batch["arm"] == "augmented" or "search_database" in batch["outputs"]:
        search_database = batch["outputs"]["search_database"]
        dda._validate_file_identity(search_database, "private search database")
        _require(
            Path(search_database["path"]).resolve().is_relative_to(path.parent)
            and (not any(search_database[key] != database["outputs"]["decoys"][key] for key in ("sha256", "size"))),
            "Private search database differs from the common all-injection database",
        )
        proof_path = path.parent / "intact_index_proofs.json"
        _identity_at(batch["outputs"]["intact_index_proofs"], proof_path, "intact index proofs")
        peptide_inputs.validate_index_proof_manifest(
            path.parent,
            batch["command"],
            path.parent / "fragger.params",
            search_database,
            int(preflight["settings"]["workflow"]["msfragger.misc.slice-db"]),
        )
    expected_workflow = dict(preflight["settings"]["workflow"])
    expected_workflow["database.db-path"] = search_database["path"]
    _require(
        search_space._parameters(Path(batch["workflow"]["path"])) == expected_workflow,
        "Executed workflow changed frozen search or acceptance settings",
    )
    expected_runs = {
        row["run"]: (row["mzml"]["sha256"], row["mzml"]["size"]) for row in preflight["runs"] if row["run"] in runs
    }
    manifest = _validated_manifest(Path(batch["manifest"]["path"]), expected_runs)
    _require(
        not any(value != [dda.EXPERIMENT_NAME, "", "DDA"] for value in manifest.values()),
        "Four-injection rescoring population changed",
    )
    parameters_path = path.parent / "fragger.params"
    parameters = search_space._parameters(parameters_path)
    _require(
        parameters.pop("database_name") == search_database["path"],
        "Executed engine used a different target/decoy database",
    )
    _require(
        not int(parameters.pop("num_threads")) < 1 and parameters == reference_policy["engine_parameters"],
        "Executed engine chemistry differs from the common-reference construction",
    )
    if new:
        _identity_at(batch["outputs"]["fragger_parameters"], parameters_path, "executed engine parameters")
    for key in ("psm", "ion", "peptide", "filter_log", "raw_scores"):
        identity = batch["outputs"][key]
        dda._validate_file_identity(identity, f"search {key}")
        _require(
            bool(Path(identity["path"]).resolve().is_relative_to(path.parent)),
            "Search report or raw scores belong to another batch",
        )
    raw_scores = _load(Path(batch["outputs"]["raw_scores"]["path"]))["files"]
    _require(
        raw_scores and any(Path(value["path"]).suffix == ".pin" for value in raw_scores),
        "Missing retained target/decoy PIN scores",
    )
    for identity in raw_scores:
        dda._validate_file_identity(identity, "raw target/decoy scores")
        _require(
            bool(Path(identity["path"]).resolve().is_relative_to(path.parent)), "Raw scores belong to another batch"
        )
    return batch, {
        "completion": dda._file_identity(path),
        "launch": dda._file_identity(launch_path),
        "executed_parameters": dda._file_identity(parameters_path),
        "filter_diagnostic": dda._filter_log_counts(Path(batch["outputs"]["filter_log"]["path"])),
    }


def _source_inputs(source_root: Path) -> tuple[dict, dict, dict, dict, pd.DataFrame]:
    preflight, accepted, accepted_identity = results._accepted_inputs(source_root)
    validate_folds(preflight["runs"], preflight["folds"])
    _require(
        accepted["acceptance"] == ACCEPTANCE and preflight["settings"]["acceptance"] == ACCEPTANCE,
        "Original acceptance differs from the three-report intersection",
    )
    _require(accepted["joins"] == results.JOIN_POLICY, "Original acceptance join policy changed")
    for row in preflight["runs"]:
        for key in ("prediction", "mzml"):
            dda._validate_file_identity(row[key], f"source acquisition {key}")
    dda._validate_file_identity(accepted["leakage_audit"], "frozen discovery leakage audit")
    source_audit = _load(Path(accepted["outputs"]["source_audit"]["path"]))
    _require(source_audit["policy"] == results.SOURCE_POLICY, "Original accession source policy changed")
    report_paths = [source_root / "results/report" / name for name in ("COMPLETE.json", "INCOMPLETE.json")]
    published_reports = [path for path in report_paths if path.is_file()]
    _require(
        len(published_reports) == 1, "Require exactly one explicitly complete or incomplete frozen report manifest"
    )
    report_path = published_reports[0]
    report = _load(report_path)
    expected_status = "complete" if report_path.name == "COMPLETE.json" else "incomplete"
    _require(
        report["status"] == expected_status and report["accepted"] == accepted_identity,
        "Frozen report status or original accepted-stage binding is inconsistent",
    )
    dda._validate_file_identity(report["producer"], "frozen report producer")
    dda._validate_file_identity(report["assessment"], "frozen report assessment")
    assessment = _load(Path(report["assessment"]["path"]))
    _require(assessment["accepted"] == accepted_identity, "Frozen assessment changed the accepted population")
    per_fold_path = source_root / "results/report/per_fold.csv"
    matches = [value for value in report["outputs"] if Path(value["path"]).resolve() == per_fold_path]
    _require(len(matches) == 1, "Frozen report must bind exactly one per_fold.csv")
    _identity_at(matches[0], per_fold_path, "frozen per-fold summary")
    frozen_counts = pd.read_csv(per_fold_path)
    _require(
        len(frozen_counts) == 3
        and set(frozen_counts.fold) == set(results.FOLD_NUMBERS)
        and frozen_counts["run"].isna().all(),
        "Frozen report is missing or duplicates a fold union",
    )
    coverage_columns = [name for name in frozen_counts if "incomplete" in name or "invalid" in name]
    qualification = {
        "status": report["status"],
        "scope": "Original exhaustive assessment status, not accepted identification-yield completeness",
        "frozen_coverage_diagnostics": frozen_counts[["fold", *coverage_columns]].to_dict("records"),
        "assessment_recomputed_or_certified": False,
    }
    return (
        preflight,
        accepted,
        source_audit,
        {
            "source_preflight": accepted["preflight"],
            "accepted": accepted_identity,
            "report": dda._file_identity(report_path),
            "frozen_per_fold": matches[0],
            "source_report_qualification": qualification,
        },
        frozen_counts.set_index("fold"),
    )


def _projected_fold(path: Path, fold: str, preflight: dict) -> pd.DataFrame:
    """Read bounded Arrow batches; never materialize the existing raw-report strings."""
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32768, columns=PROJECTED_COLUMNS):
        frame = batch.to_pandas()
        _require(
            frame.fold.isin(results.FOLD_NUMBERS).all() and frame.arm.isin(("standard", "augmented")).all(),
            "Original accepted stage contains an unexpected fold or condition",
        )
        part = frame.loc[frame.fold.eq(fold)]
        if not part.empty:
            parts.append(part)
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PROJECTED_COLUMNS)
    _validate_observations(frame, preflight["folds"][fold]["heldout"])
    return frame


def _validate_observations(frame: pd.DataFrame, runs: list[str]) -> None:
    _require(
        frame.run.isin(runs).all() and (not frame.observation_id.duplicated().any()),
        "Observation ownership is duplicated or outside the matched batch",
    )
    _require(
        not frame.duplicated(["arm", "run", "scan", "charge"]).any(),
        "Duplicate physical spectrum-charge assignment within a condition",
    )
    _require(
        bool(frame.normalized_sequence.equals(frame.sequence.map(normalize_peptide_sequence))),
        "Frozen I/L normalization differs from the current package",
    )
    expected = frame.target & frame.psm_report_member & frame.peptide_pass & frame.ion_pass
    _require(
        bool(frame.accepted.equals(expected)),
        "Accepted observations violate the independently filtered report intersection",
    )


def _ratio(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator != 0 else None,
        "status": "defined" if denominator != 0 else "undefined_zero_denominator",
    }


def _metrics(sets: dict[str, set[str]], fold: str, unit: str) -> dict:
    baseline, heldout, all_injection = (sets[name] for name in CONDITIONS.values())
    row = {"fold": fold, "unit": unit}
    for condition, values in sets.items():
        row.update(
            {
                f"{condition}_yield": len(values),
                f"{condition}_shared_with_baseline": len(values & baseline),
                f"{condition}_gains_over_baseline": len(values - baseline),
                f"{condition}_losses_vs_baseline": len(baseline - values),
                f"{condition}_net_extra_yield": len(values) - len(baseline),
            }
        )
    row.update(
        heldout_all_shared=len(heldout & all_injection),
        heldout_only=len(heldout - all_injection),
        all_injection_only=len(all_injection - heldout),
        heldout_all_union=len(heldout | all_injection),
        all_minus_heldout_yield=len(all_injection) - len(heldout),
    )
    ratios = {
        "heldout_over_all_yield": _ratio(len(heldout), len(all_injection)),
        "heldout_over_all_net_extra_yield": _ratio(len(heldout) - len(baseline), len(all_injection) - len(baseline)),
        "heldout_over_all_baseline_exclusive_gain": _ratio(len(heldout - baseline), len(all_injection - baseline)),
    }
    for label, values in ratios.items():
        row.update({f"{label}_{key}": value for key, value in values.items()})
    return row


def _validated_search_populations(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    batches: dict,
    binding: dict,
    database: dict,
    policy: dict,
    preflight: dict,
    reference: set[str],
    root: Path,
    runtime: dict,
    search_bindings: dict,
    source_audit: dict,
    source_root: Path,
) -> None:
    for fold in results.FOLD_NUMBERS:
        for arm, display_condition in CONDITIONS.items():
            new = arm == CONDITION
            stage = root / f"searches/{fold}" if new else source_root / f"searches/{fold}/{arm}"
            db_path = root / "database/COMPLETE.json" if new else source_root / f"databases/{fold}/{arm}/COMPLETE.json"
            db = database if new else _load(db_path)
            if not new:
                _require(
                    db["binding"]["preflight"] == binding["source_preflight"]
                    and db["binding"]["fold"] == fold
                    and (db["binding"]["arm"] == arm),
                    "Original database ownership or preflight differs",
                )
                construction = search_space.validate_search_construction(db, preflight["settings"])
                _require(
                    construction["common_reference"] == binding["source_reference_component"],
                    "Original database uses another common reference",
                )
                for identity in db["outputs"].values():
                    dda._validate_file_identity(identity, "original database output")
                source_binding = source_audit["bindings"][f"{fold}/{arm}"]
                _require(
                    source_binding["target_fasta"] == db["outputs"]["fasta"]
                    and source_binding["reference"] == preflight["basis"],
                    "Accepted source attribution uses another target FASTA",
                )
                accessions = _fasta_accessions(db["outputs"]["fasta"])
                _require(
                    reference <= accessions
                    and source_binding["reference_accessions"] == len(reference)
                    and (source_binding["an_accessions"] == len(accessions - reference)),
                    "Frozen source attribution accession counts differ",
                )
                _require(
                    arm != "standard"
                    or (
                        accessions == reference
                        and (
                            not any(
                                db["outputs"]["fasta"][key] != preflight["basis"][key] for key in ("size", "sha256")
                            )
                        )
                    ),
                    "Baseline differs from the frozen reference FASTA",
                )
            batches[fold, arm], search_bindings[f"{fold}/{display_condition}"] = _validate_batch(
                stage / "COMPLETE.json", preflight, binding["source_preflight"], runtime, db_path, db, policy, fold, arm
            )


def _write_yield_tables(  # noqa: PLR0913 -- explicit immutable inputs and stage state
    *,
    accepted: dict,
    appended: set[str],
    batches: int,
    database: dict,
    frozen_counts: dict,
    output: Path,
    preflight: dict,
    reference: set[str],
) -> tuple:
    metrics, totals, source_counts = [], [], []
    membership_schema = pa.schema(
        [
            ("fold", pa.string()),
            ("condition", pa.string()),
            ("unit", pa.string()),
            ("peptide", pa.string()),
            ("reference_assignment", pa.bool_()),
            ("appended_assignment", pa.bool_()),
            ("unresolved_assignment", pa.bool_()),
            ("shared_source", pa.bool_()),
            ("source_category", pa.string()),
        ]
    )
    audit_paths = []
    with pq.ParquetWriter(output / "peptide_membership.parquet", membership_schema, compression="zstd") as writer:
        for fold in results.FOLD_NUMBERS:
            original = _projected_fold(Path(accepted["outputs"]["observations"]["path"]), fold, preflight)
            summary = results.conventional_summary(original, fold)
            for key, value in summary.items():
                if key not in {"fold", "run"} and (key not in frozen_counts or frozen_counts.loc[fold, key] != value):
                    raise ValueError(f"Frozen per_fold.csv disagrees with accepted stage: {fold}/{key}")
            batch = batches[fold, CONDITION]
            new = results.accepted_observations(
                *(Path(batch["outputs"][key]["path"]) for key in ("psm", "ion", "peptide")),
                set(batch["heldout_runs"]),
                fold,
                CONDITION,
                reference_accessions=reference,
                appended_accessions=appended,
                searchable_products=pd.read_parquet(database["outputs"]["searchable_products"]["path"]),
                settings=screening.settings(preflight),
            )
            _validate_observations(new, batch["heldout_runs"])
            # Drop raw report strings before combining with the original projected fold.
            new = new[PROJECTED_COLUMNS].copy()
            audit_path = output / f"{fold}_all_injection_observation_audit.parquet"
            new.to_parquet(audit_path, index=False)
            audit_paths.append(audit_path)
            frame = pd.concat([original, new], ignore_index=True)
            for arm, condition in CONDITIONS.items():
                part = frame.loc[frame.arm.eq(arm)]
                passed = part.loc[part.accepted]
                totals.append(
                    {
                        "fold": fold,
                        "condition": condition,
                        "runs": json.dumps(preflight["folds"][fold]["heldout"]),
                        "accepted_psms": len(passed),
                        "distinct_spectra": len(passed[["run", "scan"]].drop_duplicates()),
                        "normalized_peptides": passed.normalized_sequence.nunique(),
                        "literal_peptides": passed.sequence.nunique(),
                        "psm_report_rows": len(part),
                        "accepted_unresolved_psms": int(passed.unresolved_assignment.sum()),
                        "missing_mapped_cells": int((~part.mapped_proteins_complete).sum()),
                        "accepted_missing_primary": int(passed.primary_protein.fillna("").eq("").sum()),
                    }
                )
            for unit in ("normalized_sequence", "sequence"):
                accepted_frame = frame.loc[frame.accepted]
                sets = {
                    condition: set(accepted_frame.loc[accepted_frame.arm.eq(arm), unit])
                    for arm, condition in CONDITIONS.items()
                }
                metrics.append(_metrics(sets, fold, unit))
                sources = results.source_summary(frame, unit)
                sources["arm"] = sources.arm.map(CONDITIONS)
                sources = sources.rename(columns={"arm": "condition", unit: "peptide"})
                sources["unit"] = unit
                sources = sources.sort_values(["condition", "peptide"])
                writer.write_table(pa.Table.from_pandas(sources, schema=membership_schema, preserve_index=False))
                for condition in CONDITIONS.values():
                    part = sources.loc[sources.condition.eq(condition)]
                    source_counts.append(
                        {
                            "fold": fold,
                            "condition": condition,
                            "unit": unit,
                            "accepted_peptides": len(part),
                            "categories": part.source_category.value_counts().to_dict(),
                            "shared_source": int(part.shared_source.sum()),
                            "unresolved_assignment": int(part.unresolved_assignment.sum()),
                        }
                    )
            del frame, original, new
    return metrics, totals, source_counts, audit_paths


def compare(root: Path, source_root: Path) -> dict:
    """Validate nine matched batches and publish literal and I/L-normalized set yields."""
    root, source_root = root.resolve(), source_root.resolve()
    _require(
        root != source_root and (not root.is_relative_to(source_root)) and (not source_root.is_relative_to(root)),
        "Comparison must use a separate workspace outside the read-only original",
    )
    output = root / "results/comparison"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite comparison artifacts: {output}")
    preflight, accepted, source_audit, binding, frozen_counts = _source_inputs(source_root)
    runtime = validate_search_runtime(source_root)
    database = validate_database(root, source_root)
    policy = search_space._policy(source_root)
    _require(
        policy["preflight"] == binding["source_preflight"]
        and policy["runtime"] == runtime
        and (policy["settings"] == preflight["settings"]),
        "Common reference construction uses different scientific inputs",
    )
    binding.update(
        runtime=runtime,
        database=dda._file_identity(root / "database/COMPLETE.json"),
        source_reference_component=dda._file_identity(source_root / search_space.REFERENCE_COMPONENT),
    )
    reference = _fasta_accessions(preflight["basis"])
    new_accessions = _fasta_accessions(database["outputs"]["fasta"])
    _require(bool(reference <= new_accessions), "All-injection target database lost reference accessions")
    appended = new_accessions - reference
    batches, search_bindings = {}, {}
    _validated_search_populations(
        batches=batches,
        binding=binding,
        database=database,
        policy=policy,
        preflight=preflight,
        reference=reference,
        root=root,
        runtime=runtime,
        search_bindings=search_bindings,
        source_audit=source_audit,
        source_root=source_root,
    )
    binding["searches"] = search_bindings
    output.mkdir(parents=True, exist_ok=False)
    metrics, totals, source_counts, audit_paths = _write_yield_tables(
        accepted=accepted,
        appended=appended,
        batches=batches,
        database=database,
        frozen_counts=frozen_counts,
        output=output,
        preflight=preflight,
        reference=reference,
    )
    pd.DataFrame(metrics).to_csv(output / "per_fold.csv", index=False)
    pd.DataFrame(totals).to_csv(output / "per_condition.csv", index=False)
    payload = {
        "schema": "reinjection_discovery_yield_comparison/v1",
        "status": "complete",
        "condition": CONDITION,
        "source_root": str(source_root),
        "root": str(root),
        "binding": binding,
        "acceptance": ACCEPTANCE,
        "joins": results.JOIN_POLICY,
        "conditions": list(CONDITIONS.values()),
        "fold_runs": {fold: preflight["folds"][fold]["heldout"] for fold in results.FOLD_NUMBERS},
        "per_fold": metrics,
        "per_condition": totals,
        "ratio_definitions": {
            "heldout_over_all_yield": "|heldout_augmented| / |all_injection_discovery|",
            "heldout_over_all_net_extra_yield": "(|heldout_augmented|-|baseline|) / (|all_injection_discovery|-|baseline|); signed, not constrained to [0,1]",
            "heldout_over_all_baseline_exclusive_gain": "|heldout_augmented minus baseline| / |all_injection_discovery minus baseline|",
            "zero_denominator": "JSON null, empty CSV value, status undefined_zero_denominator; numerator and denominator retained",
            "all_minus_heldout_yield": "|all_injection_discovery|-|heldout_augmented|; signed",
        },
        "source_audit": {
            "policy": results.SOURCE_POLICY,
            "original": accepted["outputs"]["source_audit"],
            "reference_fasta": preflight["basis"],
            "all_injection_fasta": database["outputs"]["fasta"],
            "reference_accessions": len(reference),
            "all_injection_appended_accessions": len(appended),
            "counts": source_counts,
        },
        "source_report_qualification": binding["source_report_qualification"],
        "limits": LIMITS
        + (
            [
                "The bound original report is explicitly INCOMPLETE for exhaustive assessment. "
                "Only its accepted identification sets and reconciled identification-yield counts are reused. "
                "This comparison does not resolve or certify the original exhaustive assessment; "
                "its frozen incomplete/invalid coverage diagnostics remain in source_report_qualification."
            ]
            if binding["source_report_qualification"]["status"] == "incomplete"
            else []
        ),
        "memory_policy": "Original observations: projected 32768-row batches, one fold at a time, excluding raw report strings. New report intersection: one four-run search at a time. No whole-cohort observation concatenation.",
        "producer": dda._file_identity(Path(__file__)),
        "command": sys.argv,
    }
    results._record(output / "comparison.json", payload)
    paths = [
        output / name for name in ("per_fold.csv", "per_condition.csv", "peptide_membership.parquet", "comparison.json")
    ] + audit_paths
    completion = {
        key: value for key, value in payload.items() if key not in {"per_fold", "per_condition", "source_audit"}
    }
    completion["outputs"] = {path.name: dda._file_identity(path) for path in paths}
    results._record(output / "COMPLETE.json", completion)
    return completion


@app.command("compare")
def compare_cli(root: Annotated[Path, typer.Option()], source_root: Annotated[Path, typer.Option()]) -> None:
    """Publish the three-condition matched identification-yield comparison."""
    typer.echo(json.dumps(compare(root, source_root), indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
