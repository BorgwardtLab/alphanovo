"""Run the plasma assignment cascade from explicit configured inputs."""

import csv
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.io import write_json_atomic, write_tsv_atomic
from experiments.plasma.provenance import framework_matching, mmseqs_search, mmseqs_target
from experiments.plasma.provenance import search_residual_mmseqs as native_mmseqs
from experiments.plasma.provenance.framework_ncbi import ncbi_framework_inputs, prepare_ncbi_framework_pairs
from experiments.plasma.provenance.ncbi_antibody_annotations import classify_annotation
from experiments.plasma.provenance.predicted_query_plan import prepare_predicted_query_plan
from experiments.plasma.provenance.provenance_common import load_config, read_mapping_evidence, read_peptides
from experiments.plasma.provenance.sequence_relation import scan_fastas

app = typer.Typer(add_completion=False)
ORDER = ("canonical", "reference_compatible", "ncbi", "airr", "mmseqs", "inferred_airr", "unassigned")


def _read_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_peptides(path: Path, peptides: set[str]) -> None:
    write_tsv_atomic(pd.DataFrame({"peptide": sorted(peptides)}), path)


def _check_partition(incoming: set[str], assigned: set[str], residual: set[str]) -> None:
    if assigned & residual:
        raise ValueError("Assigned and residual peptide sets overlap")
    if assigned | residual != incoming:
        raise ValueError("Stage output does not partition its exact incoming residual")


def _stage_one(directory: Path) -> tuple[dict, set[str], dict[str, str]]:
    manifest = json.loads((directory / "01_provenance_manifest.json").read_text())
    if manifest["stage"] != "canonical":
        raise ValueError("Expected canonical assignments")
    if manifest["anchor_bag_representation"] != "projected_complete":
        raise ValueError("Canonical evidence must contain complete projected anchor-bag variants")
    policy = {
        "q_value_max": 0.01,
        "global_q_value_max": None,
        "pep_value_max": 0.01,
        "min_peptide_length": 9,
        "lib_q_value_max": None,
        "lib_peptidoform_q_value_max": None,
    }
    if manifest["acceptance_policy"] != policy:
        raise ValueError("Cascade requires Q.Value and PEP <=0.01, length >=9, and no library/global q filters")
    summary = _read_rows(directory / "01_canonical_summary.tsv")
    categories = {row["peptide"]: row["provenance"] for row in summary}
    if len(categories) != len(summary) or set(categories.values()) - {"canonical", "unassigned"}:
        raise ValueError("Canonical summary requires unique peptides and canonical/unassigned assignments")
    residual = set(read_peptides(directory / "01_noncanonical_peptides.tsv"))
    canonical = {peptide for peptide, category in categories.items() if category == "canonical"}
    _check_partition(set(categories), canonical, residual)
    return manifest, residual, dict.fromkeys(canonical, "canonical")


def _validate_mmseqs_query_policy(config: dict) -> None:
    if config["mmseqs_query_policy"] != "complete_original_predicted_order":
        raise ValueError("MMseqs requires complete original predictions in predicted residue order")
    if config["mmseqs_acceptance"] != native_mmseqs.acceptance_policy():
        raise ValueError("MMseqs requires the selected ungapped I/L-equivalent 95% identity, 90% coverage policy")


def _validate_config(config: dict) -> list[str]:
    for name in (
        "workers",
        "threads",
        "framework_workers",
        "min_total_framework_overlap",
        "min_overlap_per_bridge_side",
        "mmseqs_target_memory_gib",
    ):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    _validate_mmseqs_query_policy(config)
    paths = [Path(config[key]) for key in ("reference_fasta", "ncbi_fasta", "framework_pairs")]
    accepted_hits = config["mmseqs_accepted_hits"]
    paths.append(Path(accepted_hits if accepted_hits is not None else config["mmseqs"]))
    matching_dir = Path(config["airr_matching_dir"])
    paths.extend(matching_dir / name for name in ("manifest.json", "airr_support.tsv", "query_evidence_kinds.tsv"))
    if config["ncbi_framework"] is not None:
        paths.extend(Path(name) for name in ncbi_framework_inputs(config["ncbi_framework"]))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not Path(config["scratch_dir"]).is_dir():
        raise NotADirectoryError(config["scratch_dir"])
    return [str(path.resolve()) for path in dict.fromkeys(paths)]


def _check_matching_population(directory: Path, peptides: set[str], acceptance_policy: dict) -> None:
    receipt = json.loads((directory / "manifest.json").read_text())
    if receipt["status"] != "complete" or receipt["scope"] != "all_accepted":
        raise ValueError(f"Require complete matching for all accepted peptides: {directory}")
    queries = pd.read_csv(directory / "query_evidence_kinds.tsv", sep="\t", usecols=["peptide"])
    if receipt["acceptance_policy"] != acceptance_policy or set(queries.peptide) != peptides:
        raise ValueError("AIRR matching and canonical projection must use the same accepted peptide population")


def _finish_stage(directory: Path, incoming: set[str], assignments: dict[str, str], receipt: dict) -> set[str]:
    residual = incoming - set(assignments)
    _check_partition(incoming, set(assignments), residual)
    _write_peptides(directory / "residual.tsv", residual)
    write_tsv_atomic(
        pd.DataFrame(sorted(assignments.items()), columns=["peptide", "provenance"]), directory / "assignments.tsv"
    )
    receipt.update(incoming_peptides=len(incoming), assigned_peptides=len(assignments), residual_peptides=len(residual))
    receipt["outputs"] = [
        str(path.relative_to(directory))
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "run.log"
    ]
    write_json_atomic(receipt, directory / "receipt.json")
    return residual


def _sequence_stage(
    directory: Path, peptides: set[str], evidence_path: Path, fastas: list[Path], config: dict
) -> dict[str, str]:
    evidence = read_mapping_evidence(evidence_path, tuple(sorted(peptides)))
    scan_fastas(evidence, fastas, directory / "matches.tsv", config["workers"])
    categories = {}
    with (directory / "matches.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if directory.name == "ncbi":
                is_ig, _reason = classify_annotation(row["description"])
                if is_ig or row["peptide"] not in categories:
                    categories[row["peptide"]] = "ncbi_ig" if is_ig else "ncbi_other"
            else:
                categories[row["peptide"]] = directory.name
    return categories


def _inference_stage(directory: Path, peptides: set[str], evidence_path: Path, config: dict) -> dict[str, str]:
    framework = config["ncbi_framework"]
    ncbi_pairs = (
        None if framework is None else prepare_ncbi_framework_pairs(framework, Path(config["ncbi_fasta"]), directory)
    )
    framework_matching.main(
        an_hits_path=directory / "input.tsv",
        airr_framework_pairs_path=Path(config["framework_pairs"]),
        ncbi_framework_pairs_path=ncbi_pairs,
        output_dir=directory,
        mass_and_bag_evidence_path=evidence_path,
        peptide_column="peptide",
        min_total_framework_overlap=config["min_total_framework_overlap"],
        min_overlap_per_bridge_side=config["min_overlap_per_bridge_side"],
        workers=config["framework_workers"],
    )
    remaining = set(read_peptides(directory / "03_non_inferred_airr_peptides.tsv"))
    if not remaining <= peptides:
        raise ValueError("Inference returned peptides outside its incoming residual")
    return dict.fromkeys(peptides - remaining, "inferred_airr")


def _mmseqs_stage(
    directory: Path, peptides: set[str], evidence_path: Path, config: dict, workflow: str
) -> dict[str, str]:
    if not peptides:
        return {}
    evidence = read_mapping_evidence(evidence_path, tuple(sorted(peptides)))
    plan = prepare_predicted_query_plan(directory / "queries", evidence, workflow)
    logger.info(
        "Predicted-order MMseqs plan: {} residual peptides, {} eligible peptides, {} complete queries",
        len(peptides),
        plan["eligible_peptide_count"],
        plan["query_count"],
    )
    state = (defaultdict(set), defaultdict(set), set())
    if plan["query_count"]:
        accepted = directory / "accepted_hits.tsv.gz"
        if config["mmseqs_accepted_hits"] is None:
            scratch_target = config["mmseqs_target_scratch_dir"]
            mmseqs_search.search(
                query_fasta=directory / "queries/queries.fasta",
                target=mmseqs_target.prepare_target(Path(config["mmseqs_database"]), Path(config["mmseqs"])),
                accepted_hits=accepted,
                scratch_dir=Path(config["scratch_dir"]),
                threads=config["threads"],
                memory_limit=config["memory_limit"],
                target_scratch_dir=None if scratch_target is None else Path(scratch_target),
            )
        else:
            accepted.symlink_to(Path(config["mmseqs_accepted_hits"]).resolve())
        mapping = {key: set(value["peptides"]) for key, value in plan["query_map"].items()}
        _accumulate_mmseqs_memberships(accepted, mapping, state)
    return _write_mmseqs_memberships(directory, state)


def _accumulate_mmseqs_memberships(accepted: Path, mapping: dict[str, set[str]], state: tuple) -> None:
    sources, taxids, ig_peptides = state
    with gzip.open(accepted, "rt") as handle:
        for hit in csv.DictReader(handle, delimiter="\t"):
            prefix = hit["theader"].split("|", 1)[0]
            if prefix not in {"ncbi", "uniref90"}:
                raise ValueError(f"Unexpected combined reference source: {hit['theader']}")
            for peptide in mapping[hit["query"]]:
                sources[peptide].add(prefix)
                if prefix == "ncbi" and classify_annotation(hit["theader"].partition(" ")[2])[0]:
                    ig_peptides.add(peptide)
                taxids[peptide].update(re.findall(r"\bTaxID=(\d+)(?:\s|$)", hit["theader"]))


def _write_mmseqs_memberships(directory: Path, state: tuple) -> dict[str, str]:
    sources, taxids, ig_peptides = state
    categories, rows = {}, []
    for peptide, matched_sources in sorted(sources.items()):
        category = "uniref90"
        if "ncbi" in matched_sources:
            category = "ncbi_partial_ig" if peptide in ig_peptides else "ncbi_partial_other"
        categories[peptide] = category
        rows.append(
            {
                "peptide": peptide,
                "provenance": category,
                "sources": ";".join(sorted(matched_sources)),
                "ncbi_any_ig": peptide in ig_peptides,
                "uniref_taxids": ";".join(sorted(taxids[peptide])),
            }
        )
    write_tsv_atomic(
        pd.DataFrame(rows, columns=["peptide", "provenance", "sources", "ncbi_any_ig", "uniref_taxids"]),
        directory / "memberships.tsv",
    )
    return categories


def _execute_stage(directory: Path, peptides: set[str], evidence: Path, config: dict, workflow: str) -> dict:
    if not peptides:
        return {}
    name = directory.name
    if name == "inferred_airr":
        return _inference_stage(directory, peptides, evidence, config)
    if name == "mmseqs":
        return _mmseqs_stage(directory, peptides, evidence, config, workflow)
    if name == "airr":
        support_path = Path(config["airr_matching_dir"]) / "airr_support.tsv"
        support = pd.read_csv(support_path, sep="\t", usecols=["peptide", "evidence"])
        return dict.fromkeys(peptides.intersection(support.loc[support.evidence.eq("direct"), "peptide"]), "airr")
    key = "reference_fasta" if name == "reference_compatible" else "ncbi_fasta"
    return _sequence_stage(directory, peptides, evidence, [Path(config[key])], config)


@app.command()
def main(
    config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
) -> None:
    """Execute the configured scientific stages into a fresh output directory.

    Parameters
    ----------
    config_path : pathlib.Path
        Plasma configuration containing explicit provenance paths and settings.
    """
    config = load_config(config_path, "provenance")
    inputs = _validate_config(config)
    stage1 = Path(config["stage1_dir"])
    manifest, residual, assignments = _stage_one(stage1)
    universe = set(assignments) | residual
    _check_matching_population(Path(config["airr_matching_dir"]), universe, manifest["acceptance_policy"])
    evidence = stage1 / "01_peptide_mapping_evidence.tsv"
    output = Path(config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(config, output / "config.json")
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "run.log")
    for name in ORDER[1:-1]:
        directory = output / name
        directory.mkdir()
        _write_peptides(directory / "input.tsv", residual)
        start = monotonic()
        current = _execute_stage(directory, residual, evidence, config, manifest["source"])
        residual = _finish_stage(
            directory,
            residual,
            current,
            {
                "stage": name,
                "inputs": inputs,
                "elapsed_seconds": monotonic() - start,
            },
        )
        if set(current) & set(assignments):
            raise ValueError("A later stage attempted to overwrite an earlier assignment")
        assignments.update(current)
        logger.info("{} assigned {}; {} residual peptides", name, len(current), len(residual))
    _check_partition(universe, set(assignments), residual)
    assignments.update(dict.fromkeys(residual, "unassigned"))
    _publish_cascade(config_path, config, inputs, manifest, assignments, residual)


def _publish_cascade(  # noqa: PLR0913
    config_path: Path,
    config: dict,
    inputs: list[str],
    manifest: dict,
    assignments: dict[str, str],
    residual: set[str],
) -> None:
    output = Path(config["output_dir"]).resolve()
    table = pd.DataFrame(
        [(manifest["source"], peptide, category) for peptide, category in sorted(assignments.items())],
        columns=["workflow", "peptide", "provenance"],
    )
    write_tsv_atomic(table, output / "peptide_provenance.tsv")
    _write_peptides(output / "residual.tsv", residual)
    write_json_atomic(
        {
            "order": ORDER,
            "status": "complete",
            "config": config,
            "inputs": inputs,
            "config_path": str(config_path.resolve()),
            "stage_receipts": [str(output / name / "receipt.json") for name in ORDER[1:-1]],
            "acceptance_policy": manifest["acceptance_policy"],
            "categories": dict(Counter(assignments.values())),
            "peptide_count": len(assignments),
            "outputs": ["peptide_provenance.tsv", "residual.tsv"],
        },
        output / "manifest.json",
    )


if __name__ == "__main__":
    app()
