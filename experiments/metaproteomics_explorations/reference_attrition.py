"""Audit frozen Figure 5 candidate attrition without changing or rerunning screening."""

import hashlib
import itertools
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations.cli import (
    BAG_BRACKET_PATTERN,
    PEPTIDE_SEQUENCE_PATTERN,
    PREDICTION_BAG_COLUMN,
    PREDICTION_PEPTIDE_COLUMN,
    PREDICTION_REQUIRED_COLUMNS,
    RESIDUE_PATTERN,
)
from experiments.metaproteomics_explorations.validation import require

app = typer.Typer(add_completion=False)
STAGES = ("valid_parent", "required_fields", "minimum_length", "minimum_resolved", "minimum_score")
STATES = ("complete_hit", "complete_no_hit", "incomplete", "invalid")
FLAGS = (
    *STATES,
    "normalized_backbone_exact",
    "literal_chemical_exact",
    "reordered_equal_composition",
    "package_mass_rewrite",
    "chemical_only_witness",
    "bag_observation_with_hit",
    "microbial",
    "human",
    "contaminant",
)
BITS = {name: 1 << position for position, name in enumerate(FLAGS)}
MECHANISMS = FLAGS[4:10]
SOURCES = FLAGS[10:]
WITNESS_FIELDS = ("normalized_sequence", "mode", "source_seed", "rewrite_rules", "package_reachable", "reference_id")


class Artifacts:
    """Verify consumed artifacts against recorded content, without validating changed producers."""

    def __init__(self) -> None:
        self.consumed: dict[str, dict] = {}

    def verify(self, binding: dict) -> Path:
        path = Path(binding["path"]).resolve()
        key = str(path)
        if key not in self.consumed:
            before = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            after = path.stat()
            require(
                (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                f"Artifact changed during verification: {path}",
            )
            actual = {"path": key, "size": after.st_size, "sha256": digest.hexdigest()}
            self.consumed[key] = actual
        actual = self.consumed[key]
        require(
            actual["size"] == binding["size"] and actual["sha256"] == binding["sha256"],
            f"Artifact content differs from producer binding: {path}",
        )
        return path

    def read_json(self, binding: dict) -> dict:
        return json.loads(self.verify(binding).read_text())

    def capture_json(self, path: Path) -> tuple[dict, dict]:
        binding = file_identity(path)
        return self.read_json(binding), binding

    def assert_unchanged(self) -> None:
        for value in self.consumed.values():
            current = file_identity(Path(value["path"]))
            require(current == value, f"Input changed during audit: {value['path']}")


def file_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": digest.hexdigest()}


def prediction_masks(frame: pd.DataFrame, selection: dict) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Apply the historical eligibility definition, keeping parent identities separate from rows.

    Parameters
    ----------
    frame : pandas.DataFrame
        Saved prediction rows in the native schema.
    selection : dict
        Recorded minimum score, length and resolved-position limits.

    Returns
    -------
    tuple
        I/L-normalized original parents and nested row masks. No beam-rank filter
        is applied. Missing score or bags remain visible before required-fields selection.
    """
    missing = (PREDICTION_REQUIRED_COLUMNS | {"spec_idx"}) - set(frame.columns)
    require(not missing, f"Missing saved prediction columns: {sorted(missing)}")
    parents = (
        frame[PREDICTION_PEPTIDE_COLUMN]
        .astype("string")
        .map(lambda value: normalize_peptide_sequence(str(value)) if pd.notna(value) else "")
    )
    valid = parents.str.fullmatch(PEPTIDE_SEQUENCE_PATTERN, na=False)
    present = frame[[PREDICTION_PEPTIDE_COLUMN, "score", PREDICTION_BAG_COLUMN]].notna().all(axis=1)
    length = valid & present & parents.str.len().ge(selection["min_length"])
    resolved = (
        frame[PREDICTION_BAG_COLUMN]
        .astype("string")
        .str.replace(BAG_BRACKET_PATTERN, "", regex=True)
        .str.count(RESIDUE_PATTERN)
    )
    coverage = length & (resolved.ge(selection["min_resolved"]) if selection["min_resolved"] > 0 else True)
    return parents, {
        "valid_parent": valid,
        "required_fields": valid & present,
        "minimum_length": length,
        "minimum_resolved": coverage.fillna(value=False),
        "minimum_score": (coverage & frame["score"].ge(selection["min_score"])).fillna(value=False),
    }


def reference_ids(path: Path) -> set[str]:
    with path.open() as handle:
        return {line[1:].split()[0] for line in handle if line.startswith(">")}


def witness_flags(parent: str, row: dict, minor_references: dict[str, set[str]], *, has_bag: bool) -> int:
    """Classify recorded witnesses without reconstructing an unrecorded anchor-bag match.

    Parameters
    ----------
    parent : str
        Original normalized candidate parent, never a generated rewrite.
    has_bag : bool
        Whether the original saved prediction contains an unresolved segment.
    row : dict
        Native screen result including completion state and witnesses.
    minor_references : dict
        Exact human and contaminant identifiers from bound reference FASTAs.

    Returns
    -------
    int
        Overlap-preserving state and witness bit mask.
    """
    status = row["status"]
    require(status in STATES, f"Unknown historical screen state: {status}")
    flags = BITS[status]
    witnesses = row["witnesses"]
    require(status != "complete_hit" or bool(witnesses), "Complete hit has no recorded witness")
    require(status != "complete_no_hit" or not witnesses, "Complete no-hit has a recorded witness")
    if status == "complete_hit" and has_bag:
        flags |= BITS["bag_observation_with_hit"]
    for witness in witnesses:
        target = witness["normalized_sequence"]
        if target == parent:
            flags |= BITS["normalized_backbone_exact"]
        if witness["mode"] == "exact":
            flags |= BITS["literal_chemical_exact"]
        seed = witness["source_seed"]
        if seed and seed != target and Counter(seed) == Counter(target):
            flags |= BITS["reordered_equal_composition"]
        if witness["rewrite_rules"]:
            flags |= BITS["package_mass_rewrite"]
        if witness["package_reachable"] is False:
            flags |= BITS["chemical_only_witness"]
        source, accession = witness["reference_id"].split(":", 1)
        require(source == "0", "Historical screen must use the bound single combined reference")
        categories = [name for name, ids in minor_references.items() if accession in ids]
        if accession.startswith("MGYG"):
            categories.append("microbial")
        require(bool(categories), f"Unattributed reference identifier: {accession}")
        for name in categories:
            flags |= BITS[name]
    return flags


def summarize_screen(frame: pd.DataFrame) -> dict:
    """Count original parent decisions and all overlapping recorded witness flags.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per original normalized parent with an accumulated ``flags`` mask.

    Returns
    -------
    dict
        Conserved retained/excluded counts, inclusive flags, pairwise overlaps
        and complete combination bins. Historical no-hit is not recertified absence.
    """
    require(not frame["normalized_sequence"].duplicated().any(), "Duplicate original parents")
    flags = frame["flags"].astype("int64")
    retained = flags.eq(BITS["complete_no_hit"])
    counts = {name: int((flags & bit).ne(0).sum()) for name, bit in BITS.items()}
    overlaps = {
        f"{left}&{right}": int(((flags & BITS[left]).ne(0) & (flags & BITS[right]).ne(0)).sum())
        for left, right in itertools.combinations(FLAGS, 2)
    }
    combinations = {
        ",".join(name for name in FLAGS if int(mask) & BITS[name]): int(count)
        for mask, count in flags.value_counts().sort_index().items()
    }
    require(sum(combinations.values()) == len(frame), "Parent combination accounting does not conserve inputs")
    return {
        "eligible_original_parents": len(frame),
        "retained_original_parents": int(retained.sum()),
        "excluded_original_parents": int((~retained).sum()),
        "inclusive_flags": counts,
        "pairwise_overlaps": overlaps,
        "complete_flag_combinations": combinations,
    }


def fasta_targets(path: Path) -> dict[str, str]:
    targets, header, chunks = {}, "", []
    with path.open() as handle:
        for line in itertools.chain(handle, [">"]):
            if line.startswith(">"):
                if header.startswith("a|alphanovo"):
                    parent = normalize_peptide_sequence("".join(chunks))
                    require(parent not in targets, "Duplicate appended target parent")
                    targets[parent] = header.split(maxsplit=1)[0]
                header, chunks = line[1:].strip(), []
            elif header.startswith("a|alphanovo"):
                chunks.append(line.strip())
    return targets


PARENT_SCHEMA = pa.schema(
    [
        ("scope", pa.string()),
        ("original_normalized_parent", pa.string()),
        ("stage_mask", pa.int64()),
    ]
)


def prediction_audit(  # noqa: C901, PLR0913 -- explicit source ownership, selection and output
    inputs: dict,
    scope_runs: dict[str, set[str]],
    selection: dict,
    artifacts: Artifacts,
    output: Path,
    chunk_rows: int,
) -> tuple[list[dict], list[dict]]:
    rows = []

    def parent_rows() -> Iterator[dict]:
        for binding in inputs["predictions"]:
            path = artifacts.verify(binding)
            run = path.name.removesuffix("_predictions.csv")
            scopes = [scope for scope, runs in scope_runs.items() if run in runs]
            require(bool(scopes), f"Prediction has no declared cohort owner: {run}")
            counters = Counter()
            spectra = {stage: set() for stage in ("saved", *STAGES)}
            for frame in pd.read_csv(
                path, usecols=sorted(PREDICTION_REQUIRED_COLUMNS | {"spec_idx"}), chunksize=chunk_rows
            ):
                parents, masks = prediction_masks(frame, selection)
                counters["saved"] += len(frame)
                spectra["saved"].update(frame["spec_idx"].dropna().tolist())
                masks_per_parent = {}
                for position, stage in enumerate(STAGES):
                    mask = masks[stage]
                    counters[stage] += int(mask.sum())
                    spectra[stage].update(frame.loc[mask, "spec_idx"].dropna().tolist())
                    for parent in set(parents.loc[mask]):
                        masks_per_parent[parent] = masks_per_parent.get(parent, 0) | (1 << position)
                for scope in scopes:
                    for parent, mask in masks_per_parent.items():
                        yield {"scope": scope, "original_normalized_parent": parent, "stage_mask": mask}
            for scope in scopes:
                rows.extend(
                    {
                        "scope": scope,
                        "run": run,
                        "stage": stage,
                        "prediction_rows": counters[stage],
                        "prediction_spectra": len(spectra[stage]),
                    }
                    for stage in ("saved", *STAGES)
                )
            typer.echo(f"Counted saved predictions: {run}")

    grouped_counts = Counter()
    with tempfile.TemporaryDirectory(prefix="metaproteomics-attrition-") as directory:
        raw, ordered = Path(directory) / "raw.parquet", Path(directory) / "ordered.parquet"
        relations.write_rows(raw, PARENT_SCHEMA, parent_rows(), batch_size=chunk_rows)
        relation = relations.external_sort(
            raw, ordered, ("scope", "original_normalized_parent"), memory_bytes=64 * 1024**2
        )

        def merged_rows() -> Iterator[dict]:
            for (scope, parent), group in itertools.groupby(
                relations.scan_rows(relation), key=lambda row: (row["scope"], row["original_normalized_parent"])
            ):
                mask = 0
                for row in group:
                    mask |= row["stage_mask"]
                grouped_counts[scope, mask] += 1
                yield {"scope": scope, "original_normalized_parent": parent, "stage_mask": mask}

        relations.write_rows(output, PARENT_SCHEMA, merged_rows(), batch_size=chunk_rows)
    summary = []
    for scope in scope_runs:
        for stage in ("saved", *STAGES):
            selected = [row for row in rows if row["scope"] == scope and row["stage"] == stage]
            parents = (
                None
                if stage == "saved"
                else sum(
                    count
                    for (parent_scope, mask), count in grouped_counts.items()
                    if parent_scope == scope and mask & (1 << STAGES.index(stage))
                )
            )
            summary.append(
                {
                    "scope": scope,
                    "stage": stage,
                    "prediction_rows": sum(row["prediction_rows"] for row in selected),
                    "prediction_spectra": sum(row["prediction_spectra"] for row in selected),
                    "original_normalized_parents": parents,
                }
            )
    return rows, summary


def prediction_receipt(inputs: dict, scope_runs: dict, selection: dict, output: Path, producer: dict) -> dict:
    return {
        "schema": "alphanovo.reference_attrition.predictions.v1",
        "prediction_bindings": inputs["predictions"],
        "scope_runs": {scope: sorted(runs) for scope, runs in scope_runs.items()},
        "selection": selection,
        "producer": producer,
        "stage_bits": {name: 1 << pos for pos, name in enumerate(STAGES)},
        "outputs": {
            name: file_identity(output / name)
            for name in (
                "prediction_runs.tsv",
                "prediction_stages.tsv",
                "prediction_parent_stages.parquet",
            )
        },
    }


def reuse_predictions(  # noqa: PLR0913
    root: Path, inputs: dict, scope_runs: dict, selection: dict, artifacts: Artifacts, output: Path
) -> tuple[list[dict], list[dict], dict]:
    receipt, binding = artifacts.capture_json(root / "PREDICTION_COMPLETE.json")
    require(receipt["schema"] == "alphanovo.reference_attrition.predictions.v1", "Unknown prediction-stage receipt")
    require(receipt["prediction_bindings"] == inputs["predictions"], "Prediction reuse has different raw sources")
    require(
        receipt["scope_runs"] == {scope: sorted(runs) for scope, runs in scope_runs.items()},
        "Prediction reuse has different cohorts",
    )
    require(receipt["selection"] == selection, "Prediction reuse has different eligibility")
    require(
        receipt["stage_bits"] == {name: 1 << pos for pos, name in enumerate(STAGES)},
        "Prediction reuse has different stage definitions",
    )
    artifacts.verify(receipt["producer"])
    for prediction in inputs["predictions"]:
        artifacts.verify(prediction)
    for name, source in receipt["outputs"].items():
        require(
            name
            in {
                "prediction_runs.tsv",
                "prediction_stages.tsv",
                "prediction_parent_stages.parquet",
            },
            "Unexpected prediction-stage output",
        )
        shutil.copyfile(artifacts.verify(source), output / name)
    runs = pd.read_csv(output / "prediction_runs.tsv", sep="\t").to_dict("records")
    stages = pd.read_csv(output / "prediction_stages.tsv", sep="\t").to_dict("records")
    for row in stages:
        value = row["original_normalized_parents"]
        row["original_normalized_parents"] = int(value) if pd.notna(value) else None
    return runs, stages, binding


def projected_screen_columns(table: pq.ParquetFile) -> list[str]:
    fields = ["observation_id", "run", "prediction_row", "candidate_id", "status"]
    paths = [table.schema.column(index).path for index in range(len(table.schema))]
    prefix = "witnesses.list.element."
    if not any(path.startswith(prefix) for path in paths):
        return [*fields, "witnesses"]
    for name in WITNESS_FIELDS:
        require(any(path.startswith(prefix + name) for path in paths), f"Missing native witness field: {name}")
    return [*fields, *(prefix + name for name in WITNESS_FIELDS)]


def screen_audit(  # noqa: PLR0913, PLR0915
    crossfit_root: Path, preflight: dict, prepared: dict, artifacts: Artifacts, output: Path, chunk_rows: int
) -> tuple[dict, dict[str, set[str]]]:
    minor = {name: reference_ids(artifacts.verify(preflight["references"][name])) for name in ("human", "contaminant")}
    results, retained_sets, all_flags, all_counts = {}, {}, {}, Counter()
    physical_states = Counter()
    physical_seen = {}
    physical_owners = Counter()
    for fold in ("A", "B", "C"):
        discovery, discovery_id = artifacts.capture_json(crossfit_root / "discovery" / fold / "COMPLETE.json")
        screen, screen_id = artifacts.capture_json(crossfit_root / "screen" / fold / "COMPLETE.json")
        require(screen["discovery"]["sha256"] == discovery_id["sha256"], "Screen/discovery binding mismatch")
        require(screen["reference"] == preflight["basis"], "Screen reference differs from frozen reference")
        obs = pd.read_parquet(
            artifacts.verify(discovery["outputs"]["observations"]),
            columns=[
                "observation_id",
                "run",
                "prediction_row",
                "candidate_id",
                "normalized_sequence",
                "sequence_with_bags",
            ],
        )
        require(obs["run"].isin(preflight["folds"][fold]["discovery"]).all(), "Held-out prediction leakage")
        require(not obs["observation_id"].duplicated().any(), "Duplicate discovery observation")
        owners = {
            row.observation_id: (
                row.run,
                row.prediction_row,
                row.candidate_id,
                row.normalized_sequence,
                row.sequence_with_bags,
            )
            for row in obs.itertuples(index=False)
        }
        del obs
        flags_by_parent, counts_by_parent, states = {}, Counter(), Counter()
        screened_seen = set()
        screen_table = pq.ParquetFile(artifacts.verify(screen["outputs"]["observations"]))
        for batch in screen_table.iter_batches(batch_size=chunk_rows, columns=projected_screen_columns(screen_table)):
            for row in batch.to_pylist():
                observation_id = row["observation_id"]
                require(observation_id not in screened_seen, "Duplicate screened observation")
                screened_seen.add(observation_id)
                require(observation_id in owners, "Screen has an unknown discovery observation")
                owner = owners[observation_id]
                require(
                    owner[:3] == (row["run"], row["prediction_row"], row["candidate_id"]),
                    "Screen owner mismatch",
                )
                parent = owner[3]
                require(
                    hashlib.sha256(parent.encode()).hexdigest() == row["candidate_id"],
                    "Candidate is not original normalized parent",
                )
                flags = witness_flags(parent, row, minor, has_bag="[" in owner[4])
                flags_by_parent[parent] = flags_by_parent.get(parent, 0) | flags
                counts_by_parent[parent] += 1
                states[row["status"]] += 1
                physical = (row["run"], row["prediction_row"])
                physical_owners[physical] += 1
                if physical not in physical_seen:
                    physical_seen[physical] = (parent, flags)
                    all_flags[parent] = all_flags.get(parent, 0) | flags
                    all_counts[parent] += 1
                    physical_states[row["status"]] += 1
                else:
                    require(
                        physical_seen[physical] == (parent, flags), "Repeated fold owners disagree on scientific flags"
                    )
        require(screened_seen == set(owners), "Screen lacks complete discovery-row coverage")
        frame = parent_frame(flags_by_parent, counts_by_parent)
        recorded = prepared["prepared_databases"][f"crossfit_{fold}"]
        retained = reconcile_retention(frame, recorded, artifacts)
        frame.to_parquet(output / f"crossfit_{fold}_parents.parquet", index=False)
        summary = summarize_screen(frame)
        summary["observation_states"] = dict(states)
        summary["discovery_runs"] = discovery["discovery_runs"]
        summary["recorded_screen"] = screen_id
        results[f"crossfit_{fold}"] = summary
        retained_sets[f"crossfit_{fold}"] = retained
        typer.echo(f"Audited historical screen: fold {fold}")
    frame = parent_frame(all_flags, all_counts)
    retained = reconcile_retention(frame, prepared["prepared_databases"]["all12"], artifacts)
    frame.to_parquet(output / "all12_parents.parquet", index=False)
    summary = summarize_screen(frame)
    summary["observation_states"] = dict(physical_states)
    summary["physical_observations"] = len(physical_seen)
    summary["fold_owner_observations"] = sum(sum(r["observation_states"].values()) for r in results.values())
    require(
        summary["fold_owner_observations"] == 2 * len(physical_seen)
        and all(count == 2 for count in physical_owners.values()),
        "Physical discovery ownership is not exactly two folds",
    )
    results["all12"] = summary
    retained_sets["all12"] = retained
    return results, retained_sets


def parent_frame(flags: dict[str, int], counts: Counter) -> pd.DataFrame:
    frame = pd.DataFrame({"normalized_sequence": list(flags), "flags": list(flags.values())})
    frame["observation_count"] = frame["normalized_sequence"].map(counts)
    frame["retained"] = frame["flags"].eq(BITS["complete_no_hit"])
    for name, bit in BITS.items():
        frame[name] = (frame["flags"] & bit).ne(0)
    return frame.sort_values("normalized_sequence").reset_index(drop=True)


def reuse_screens(  # noqa: PLR0913
    root: Path, inputs: dict, selection: dict, prepared: dict, artifacts: Artifacts, output: Path
) -> tuple[dict, dict[str, set[str]], dict]:
    completion, binding = artifacts.capture_json(root / "COMPLETE.json")
    require(completion["status"] == "complete", "Screen reuse requires a completed audit")
    previous = artifacts.read_json(completion["audit"])
    require(previous["schema"] == "alphanovo.reference_attrition.v1", "Unknown screen-stage audit schema")
    require(previous["inputs"] == inputs, "Screen reuse has different frozen inputs")
    require(previous["selection"] == selection, "Screen reuse has different eligibility")
    require(previous["screen_flags"] == BITS, "Screen reuse has different witness definitions")
    artifacts.verify(previous["producer"])
    for source in previous["verified_consumed_artifacts"]:
        artifacts.verify(source)
    results, retained = {}, {}
    for scope in ("crossfit_A", "crossfit_B", "crossfit_C", "all12"):
        source = artifacts.verify(previous["exports"][f"{scope}_parents.parquet"])
        frame = pd.read_parquet(source)
        reconstructed = parent_frame(
            dict(zip(frame["normalized_sequence"], frame["flags"], strict=True)),
            Counter(dict(zip(frame["normalized_sequence"], frame["observation_count"], strict=True))),
        )
        require(reconstructed.equals(frame), f"Screen reuse parent flags are inconsistent: {scope}")
        recount = summarize_screen(frame)
        original = previous["screens"][scope]
        require(all(original[key] == value for key, value in recount.items()), "Screen reuse counts differ")
        require(
            int(frame["observation_count"].sum()) == sum(original["observation_states"].values()),
            "Screen reuse observation counts differ",
        )
        retained[scope] = reconcile_retention(frame, prepared["prepared_databases"][scope], artifacts)
        shutil.copyfile(source, output / source.name)
        results[scope] = original
    return results, retained, binding


def reconcile_retention(frame: pd.DataFrame, recorded: dict, artifacts: Artifacts) -> set[str]:
    prior = pd.read_parquet(artifacts.verify(recorded["retention"]), columns=["normalized_sequence", "retained"])
    require(not prior["normalized_sequence"].duplicated().any(), "Recorded retention duplicates normalized parents")
    require(
        set(prior["normalized_sequence"]) == set(frame["normalized_sequence"]), "Screen/retention parent cohort differs"
    )
    retained = set(frame.loc[frame["retained"], "normalized_sequence"])
    require(
        retained == set(prior.loc[prior["retained"], "normalized_sequence"]),
        "Reconstructed retention differs from recorded decisions",
    )
    targets = fasta_targets(artifacts.verify(recorded["plain_additions"]))
    require(retained == set(targets), "Retained parents differ from target FASTA")
    require(len(retained) == recorded["population"]["retained_targets"], "Prepared retained target count differs")
    return retained


def acceptance_audit(reports: dict, artifacts: Artifacts, retained_sets: dict[str, set[str]]) -> dict:
    output = reports["outputs"]
    result = {"policy": reports["policy"], "scopes": {}}
    pooled = pd.read_parquet(artifacts.verify(output["pooled_cohort"]))
    pooled_members = pd.read_parquet(artifacts.verify(output["pooled_membership"]))
    pooled_peptides = pd.read_parquet(
        artifacts.verify(output["pooled_peptide_reports"]),
        columns=["normalized_sequence", "arm", "primary_appended_assignment"],
    )
    require(not pooled["normalized_sequence"].duplicated().any(), "Pooled cohort duplicates normalized sequences")
    require(
        not pooled_members[["normalized_sequence", "arm"]].duplicated().any(),
        "Pooled PSM membership duplicates normalized sequences within an arm",
    )
    require(
        set(pooled.loc[pooled["appended"], "normalized_sequence"]) <= retained_sets["pooled"],
        "Pooled PSM-derived appended sequence is not a retained intact original parent",
    )
    require(
        set(pooled_peptides.loc[pooled_peptides["primary_appended_assignment"], "normalized_sequence"])
        <= retained_sets["pooled"],
        "Pooled peptide-report appended sequence is not a retained intact original parent",
    )
    result["scopes"]["pooled"] = {
        "accepted_psm_derived_normalized_sequences": len(pooled),
        "accepted_psm_derived_appended_normalized_sequences": int(pooled["appended"].sum()),
        "accepted_psms": int(pooled["accepted_psms"].sum()),
        "accepted_psm_derived_normalized_sequences_by_condition": pooled_members.groupby("arm").size().to_dict(),
        "independent_peptide_report_normalized_sequences_by_condition": pooled_peptides.groupby("arm")[
            "normalized_sequence"
        ]
        .nunique()
        .to_dict(),
        "independent_peptide_report_appended_normalized_sequences_by_condition": pooled_peptides.loc[
            pooled_peptides["primary_appended_assignment"]
        ]
        .groupby("arm")["normalized_sequence"]
        .nunique()
        .reindex(sorted(pooled_peptides["arm"].unique()), fill_value=0)
        .to_dict(),
    }
    members = pd.read_parquet(artifacts.verify(output["reinjection_membership"]))
    groups = pd.read_parquet(artifacts.verify(output["reinjection_source_groups"]))
    for (fold, condition), frame in members.groupby(["fold", "condition"]):
        subgroups = groups.loc[groups["fold"].eq(fold) & groups["condition"].eq(condition)]
        parents = retained_sets["all12" if condition == "all_injection_discovery" else f"crossfit_{fold}"]
        appended = set(frame.loc[frame["appended_assignment"], "normalized_sequence"])
        require(appended <= parents, "Accepted appended sequence is not a retained intact original parent")
        result["scopes"][f"{fold}:{condition}"] = {
            "accepted_normalized_sequences": len(frame),
            "accepted_appended_normalized_sequences": len(appended),
            "accepted_appended_only_normalized_sequences": int(
                (frame["appended_assignment"] & ~frame["reference_assignment"] & ~frame["unresolved_assignment"]).sum()
            ),
            "accepted_an_only_mass_groups": int(subgroups["an_only"].sum()),
            "accepted_mass_groups": len(subgroups),
        }
    result["matched_group_yields"] = artifacts.read_json(output["reinjection_yields"])
    result["pooled_endpoints"] = artifacts.read_json(output["pooled_endpoints"])
    return result


def mapping_audit(artwork: dict, artifacts: Artifacts) -> dict:
    taxonomy = artifacts.read_json(artwork["inputs"]["taxonomy"])
    reduction = artifacts.read_json(taxonomy["inputs"]["reduction"])
    data = artifacts.read_json(taxonomy["inputs"]["data"])
    require(
        taxonomy["inputs"]["prepared"] == artwork["inputs"]["prepared"], "Taxonomy belongs to another prepared search"
    )
    owners = pd.read_parquet(
        artifacts.verify(reduction["files"]["owner_outcomes.parquet"]), columns=["source", "bag_status", "status"]
    )
    return {
        "purpose": "Subsequent taxonomic mapping, not candidate selection or deletions",
        "policy": taxonomy["policy"],
        "population": reduction["population"],
        "peptide_summary": reduction["peptide_summary"],
        "owner_summary": reduction["owner_summary"],
        "bag_status_by_assignment": [
            {"source": source, "bag_status": status, "accepted_psm_owners": int(count)}
            for (source, status), count in owners.groupby(["source", "bag_status"], dropna=False).size().items()
        ],
        "source_group_counts": data["source_group_counts"],
        "rank_resolution_totals": data["rank_resolution_totals"],
    }


def write_review(summary: dict, output: Path) -> None:
    lines = [
        "# Figure 5 reference-screening attrition audit",
        "",
        "This pass recounts frozen input and accepted-output artifacts without changing a threshold, rerunning matching or modifying raw data.",
        "",
        "The counts below use original I/L-normalized candidate parents. Native fold ownership is separate from physical predictions. Historical no-hit statuses are not a new certification under the current exhaustive reference policy.",
        "",
        "| Discovery input | Saved predictions / saved spectrum IDs | Eligible original parents | Reference-screen exclusions | Retained target parents |",
        "|---|---:|---:|---:|---:|",
    ]
    for scope in ("pooled", "crossfit_A", "crossfit_B", "crossfit_C", "all12"):
        saved = next(
            row["prediction_rows"]
            for row in summary["prediction_stages"]
            if row["scope"] == scope and row["stage"] == "saved"
        )
        if scope == "pooled":
            values = summary["pooled_screen"]["statistics"]
            eligible, retained = values["peptide_count_unique"], values["appended"]
        else:
            values = summary["screens"][scope]
            eligible, retained = values["eligible_original_parents"], values["retained_original_parents"]
        lines.append(f"| {scope} | {saved:,} | {eligible:,} | {eligible - retained:,} | {retained:,} |")
    lines.extend(
        [
            "",
            "## What changed and why",
            "",
            "The new CLI exports missing row, spectrum and original-parent stage accounting, native completion-state combinations, inclusive witness flags and pairwise overlaps. It verifies consumed file content and checks reconstructed parent retention against the exact frozen decisions and plain intact target FASTAs. Current corrected acceptance reports supply distinct sequences and the existing mass-group yields.",
            "",
            "The historical pooled receipt's `rows_total` is already length/resolution eligible. `prediction_stages.tsv` now makes the total saved prediction denominator explicit. Eligibility runs in its original order: required valid fields, length, resolved positions, then score; these stage losses are not score-conditional false-negative estimates.",
            "",
            "Pooled anchor-bag selection was disabled, mass equivalence used at most one substitution, and the planned custom depth-two screen was not applied. Exact and subsequent mass exclusions are disjoint producer-stage counts. Deleted-parent identities are reconstructed as eligible original parents minus the intact retained target FASTA. Individual exact-versus-mass witness attribution, overlaps and reference-component labels were not exported and remain unavailable.",
            "",
            "Reinjection witness flags separate exact backbone/chemistry, equal-composition reordering, recorded package rewrites, chemical-only witnesses and bag-associated hits. A bag-associated hit is not evidence that the bag caused exclusion. Generated mass rewrites never become extra original parents.",
            "",
            "Later taxonomic mapping is exported separately. It includes bag-based mapping and incomplete search/taxonomy outcomes but does not remove original candidate parents. Its PSM-derived sequence population differs from the independent peptide-report mass-group endpoint.",
            "",
            "## Evidence still missing",
            "",
            "- True false-negative rates require independently known novel sequences or appropriate controls; attrition alone cannot reveal how many excluded parents were real additions.",
            "- Individual pooled exact-versus-mass witness attribution and full bag/isobaric/reference/contaminant overlaps require a provenance-preserving producer export or a separately authorized rerun of the frozen matcher. Reconstructed deleted-parent identities and surviving aggregate counters cannot recover those witness labels.",
            "- Historical reference-screen completeness is not recertified here. Current exhaustive-policy validation remains a separate requirement.",
            "- Accepted stool application results have their original search confidence definitions; this accounting is not an application-specific entrapment FDR certification.",
            "",
            "Complete combinations, pairwise overlaps, status counts, current accepted sequence/group yields and content bindings are in `audit.json`; per-parent evidence is in the Parquet exports.",
            "",
        ]
    )
    (output / "REVIEW.md").write_text("\n".join(lines))


@app.command()
def audit(  # noqa: PLR0913, PLR0915
    *,
    publication_root: Annotated[Path, typer.Option(help="Canonical Figure 5 summary containing MAIN_ARTWORK.json.")],
    pooled_generation_root: Annotated[Path, typer.Option(help="Frozen pooled candidate generation root.")],
    output_root: Annotated[Path, typer.Option(help="New ignored output directory in this worktree.")],
    pooled_construction_record: Annotated[
        Path, typer.Option(help="Bound executed pooled candidate-construction INPUTS.json.")
    ],
    prediction_audit_root: Annotated[
        Path | None, typer.Option(help="Explicit completed prediction-stage receipt to reuse.")
    ] = None,
    screen_audit_root: Annotated[
        Path | None, typer.Option(help="Explicit completed content-bound native screen-stage audit to reuse.")
    ] = None,
    chunk_rows: int = 2048,
) -> None:
    """Export original-parent attrition, native witness overlaps and current accepted yields."""
    require(1 <= chunk_rows <= 100_000, "Chunk rows must be between 1 and 100000")
    repo = Path(__file__).resolve().parents[2]
    output_root = output_root.resolve()
    require(
        output_root.is_relative_to(repo / "outputs"), "Audit outputs must remain in this worktree's ignored outputs/"
    )
    require(not output_root.exists(), "Audit output directory already exists; use a new directory")
    require("outputs/" in (repo / ".gitignore").read_text().splitlines(), "Audit result path is not git ignored")
    artifacts = Artifacts()
    artwork, artwork_id = artifacts.capture_json(publication_root / "MAIN_ARTWORK.json")
    prepared = artifacts.read_json(artwork["inputs"]["prepared"])
    reports = artifacts.read_json(artwork["inputs"]["results"])
    pooled, pooled_id = artifacts.capture_json(pooled_generation_root / "generation" / "COMPLETE.json")
    pooled_inputs = artifacts.read_json(pooled["inputs"])
    measured, measured_id = artifacts.capture_json(pooled_construction_record)
    construction = measured["candidate_construction"]
    require(
        measured["candidate_generation"]["sha256"] == pooled["inputs"]["sha256"],
        "Pooled construction belongs to different inputs",
    )
    require(
        any(value["sha256"] == pooled_id["sha256"] for value in measured["provenance"].values()),
        "Pooled generation is not bound by construction evidence",
    )
    require(
        not construction["use_anchor_bags"]
        and construction["mass_equiv_max_substitutions"] == 1
        and not construction["custom_depth_two_screen_applied"],
        "Unsupported pooled historical screening definition",
    )
    crossfit_root = Path(prepared["prepared_databases"]["crossfit_A"]["retention"]["path"]).parents[3]
    preflight, preflight_id = artifacts.capture_json(crossfit_root / "preflight" / "COMPLETE.json")
    selection = preflight["settings"]["selection"]
    require(
        all(selection[key] == pooled_inputs["filters"][key] for key in ("min_score", "min_length", "min_resolved")),
        "Pooled and crossfit eligibility thresholds differ",
    )
    require(
        set(pooled_inputs["runs"]) == set(prepared["historical_acquisitions"]),
        "Pooled saved predictions differ from current 48-run acquisition cohort",
    )
    scope_runs = {
        "pooled": set(pooled_inputs["runs"]),
        "all12": {r["run"] for r in preflight["runs"]},
        **{f"crossfit_{fold}": set(value["discovery"]) for fold, value in preflight["folds"].items()},
    }
    output_root.mkdir(parents=True)
    shutil.copyfile(Path(__file__), output_root / "AUDIT_PRODUCER.py")
    summary = {
        "schema": "alphanovo.reference_attrition.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "historical_accounting_not_reference_absence_recertification",
        "selection": selection,
        "inputs": {
            "artwork": artwork_id,
            "pooled_generation": pooled_id,
            "crossfit_preflight": preflight_id,
            "pooled_construction": measured_id,
        },
        "producer": file_identity(output_root / "AUDIT_PRODUCER.py"),
        "stage_bits": {name: 1 << pos for pos, name in enumerate(STAGES)},
        "screen_flags": BITS,
        "units": {
            "predictions": "all saved rows, including all saved beam ranks",
            "prediction_spectra": "run plus saved spec_idx; charge excluded; distinct from native search scan",
            "parent": "original unmodified prediction normalized I/L by the package; generated rewrites never counted as parents",
            "screen_observation": "run plus original saved prediction row; fold ownership retained separately",
            "accepted_sequence": "current corrected report's I/L-normalized observed sequence",
            "mass_group": "current corrected report's existing group definition; no new clustering",
        },
        "limitations": [
            "Attrition is not a false-negative-rate estimate: true excluded additions are unknown.",
            "Historical complete_no_hit statuses are reused, not recertified under current exhaustive reference policy.",
            "Pooled exclusion identities are reconstructed from eligibility and retained parents; individual exact-versus-mass witness labels, per-reference labels and overlaps were not exported.",
            "Reordered equal-composition witnesses and bag-associated observations are distinct from a recorded anchor-bag matcher outcome.",
            "Native complete-hit witnesses include spectrum-compatible chemical alternatives not reachable by package mass rewrites.",
            "Human/contaminant identifiers use their bound FASTAs; microbial MGYG identifiers follow the bound UHGP convention.",
            "Inputs consumed by this audit are content verified; ancestral bindings are retained without rerunning their historical producer proofs.",
        ],
    }
    if prediction_audit_root is not None:
        per_run, stages, prediction_binding = reuse_predictions(
            prediction_audit_root, pooled_inputs, scope_runs, selection, artifacts, output_root
        )
        summary["prediction_stage_reuse"] = prediction_binding
    if prediction_audit_root is None:
        per_run, stages = prediction_audit(
            pooled_inputs, scope_runs, selection, artifacts, output_root / "prediction_parent_stages.parquet", 65536
        )
        pd.DataFrame(per_run).to_csv(output_root / "prediction_runs.tsv", sep="\t", index=False)
        stage_frame = pd.DataFrame(stages)
        stage_frame["original_normalized_parents"] = stage_frame["original_normalized_parents"].astype("Int64")
        stage_frame.to_csv(output_root / "prediction_stages.tsv", sep="\t", index=False)
        stage_receipt = prediction_receipt(pooled_inputs, scope_runs, selection, output_root, summary["producer"])
        (output_root / "PREDICTION_COMPLETE.json").write_text(json.dumps(stage_receipt, indent=2) + "\n")
    summary["prediction_stages"] = stages
    if screen_audit_root is None:
        summary["screens"], retained = screen_audit(
            crossfit_root, preflight, prepared, artifacts, output_root, chunk_rows
        )
    else:
        summary["screens"], retained, summary["screen_stage_reuse"] = reuse_screens(
            screen_audit_root, summary["inputs"], selection, prepared, artifacts, output_root
        )
    for scope, values in summary["screens"].items():
        eligible = {
            row["original_normalized_parent"]
            for row in relations.scan_rows(output_root / "prediction_parent_stages.parquet")
            if row["scope"] == scope and row["stage_mask"] & (1 << STAGES.index("minimum_score"))
        }
        frame = pd.read_parquet(output_root / f"{scope}_parents.parquet", columns=["normalized_sequence"])
        require(
            eligible == set(frame["normalized_sequence"]), f"Raw eligibility differs from native discovery: {scope}"
        )
        require(values["eligible_original_parents"] == len(eligible), "Eligibility parent counts differ")
    stats = pooled["statistics"]
    pooled_stage = next(row for row in stages if row["scope"] == "pooled" and row["stage"] == "minimum_score")
    require(
        pooled_stage["original_normalized_parents"] == stats["peptide_count_unique"],
        "Pooled eligible parent count differs from producer",
    )
    require(
        pooled_stage["prediction_rows"] == stats["rows_passed_score"],
        "Pooled eligible row count differs from producer",
    )
    require(
        stats["peptide_count_unique"] == stats["match_exact"] + stats["match_mass_equiv"] + stats["appended"],
        "Pooled staged exclusions do not conserve parents",
    )
    require(
        stats["match_bag"] == stats["bag_patterns_searched"] == stats["unsearchable_skipped"] == 0,
        "Unexpected pooled bag or unsearchable stage",
    )
    retained["pooled"] = set(fasta_targets(artifacts.verify(pooled["fasta"])))
    require(len(retained["pooled"]) == stats["appended"], "Pooled retained FASTA count differs")
    pooled_eligible = {
        row["original_normalized_parent"]
        for row in relations.scan_rows(output_root / "prediction_parent_stages.parquet")
        if row["scope"] == "pooled" and row["stage_mask"] & (1 << STAGES.index("minimum_score"))
    }
    require(retained["pooled"] <= pooled_eligible, "Pooled retained targets include an ineligible original parent")
    pooled_parents = pd.DataFrame({"normalized_sequence": sorted(pooled_eligible)})
    pooled_parents["retained"] = pooled_parents["normalized_sequence"].isin(retained["pooled"])
    pooled_parents["decision"] = pooled_parents["retained"].map(
        {True: "retained", False: "reference_screen_excluded_unattributed"}
    )
    pooled_parents.to_parquet(output_root / "pooled_parents.parquet", index=False)
    require(
        int((~pooled_parents["retained"]).sum()) == stats["match_exact"] + stats["match_mass_equiv"],
        "Pooled reconstructed exclusions differ from aggregate producer counts",
    )
    summary["pooled_screen"] = {
        "statistics": stats,
        "executed_construction": construction,
        "anchor_bag_selection": "not_applied",
        "mass_equivalence_depth": 1,
        "custom_depth_two_screen": "not_applied",
        "per_parent_exclusion_witnesses": None,
        "overlap_counts": None,
        "per_reference_exclusion_counts": None,
        "original_parent_decisions": "pooled_parents.parquet; individual witness labels unavailable",
    }
    summary["acceptance"] = acceptance_audit(reports, artifacts, retained)
    summary["taxonomic_mapping"] = mapping_audit(artwork, artifacts)
    artifacts.assert_unchanged()
    summary["verified_consumed_artifacts"] = list(artifacts.consumed.values())
    summary["exports"] = {
        name: file_identity(output_root / name)
        for name in (
            "prediction_runs.tsv",
            "prediction_stages.tsv",
            "prediction_parent_stages.parquet",
            "pooled_parents.parquet",
            "crossfit_A_parents.parquet",
            "crossfit_B_parents.parquet",
            "crossfit_C_parents.parquet",
            "all12_parents.parquet",
        )
    }
    (output_root / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_review(summary, output_root)
    (output_root / "COMPLETE.json").write_text(
        json.dumps({"audit": file_identity(output_root / "audit.json"), "status": "complete"}, indent=2) + "\n"
    )
    typer.echo(f"Completed historical attrition audit: {output_root}")


if __name__ == "__main__":
    app()
