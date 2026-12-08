"""Assign each accepted plasma peptide to the first matching source in the cascade.

Start with canonical assignments. Recorded variants and isoforms of reference proteins then take
their peptides, including peptides that the search assigned to the reference. The remaining peptide
set passes through donor AIRR repertoires, NCBI, partial MMseqs alignments and framework inference.
Each stage writes its assignments and residual peptides. The NCBI stage records matches for every
peptide outside the reference, so peptides assigned to AIRR keep their NCBI evidence.
"""

import csv
from collections import Counter
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.utils.io import dict2json, write_tsv_atomic
from alphanovo.utils.logging import configure_logging
from experiments.plasma.provenance import framework_matching, mmseqs, reference_variants
from experiments.plasma.provenance.framework_ncbi import prepare_ncbi_framework_pairs
from experiments.plasma.provenance.ncbi_antibody_annotations import is_antibody_annotation
from experiments.plasma.provenance.provenance_common import read_mapping_evidence, read_peptides
from experiments.plasma.provenance.sequence_relation import scan_fastas


def _write_peptides(path: Path, peptides: set[str]) -> None:
    write_tsv_atomic(pd.DataFrame({"peptide": sorted(peptides)}), path)


def _ncbi_stage(directory: Path, peptides: set[str], evidence_path: Path, config: dict) -> dict[str, str]:
    noncanonical = read_peptides(Path(config["stage1_dir"]) / "01_noncanonical_peptides.tsv")
    evidence = read_mapping_evidence(evidence_path, tuple(sorted(noncanonical)))
    matches = directory / "matches.tsv"
    scan_fastas(evidence, [Path(config["ncbi_fasta"])], matches, config["workers"])
    categories = {}
    with matches.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            peptide = row["peptide"]
            # One immunoglobulin record makes the peptide NCBI IG, whatever its other matches.
            if is_antibody_annotation(row["description"]):
                categories[peptide] = "ncbi_ig"
            else:
                categories.setdefault(peptide, "ncbi_other")
    return {peptide: category for peptide, category in categories.items() if peptide in peptides}


def _airr_stage(_directory: Path, peptides: set[str], _evidence_path: Path, config: dict) -> dict[str, str]:
    support = pd.read_csv(
        Path(config["airr_matching_dir"]) / "airr_support.tsv", sep="\t", usecols=["peptide", "evidence"]
    )
    return dict.fromkeys(peptides.intersection(support.loc[support.evidence.eq("direct"), "peptide"]), "airr")


def _ncbi_pairs_path(settings: dict) -> Path | None:
    """Return the cascade's NCBI framework-pair table, or None when NCBI frameworks are not used."""
    return None if settings["ncbi_framework"] is None else Path(settings["output_dir"]) / "ncbi_framework_pairs.tsv"


def _inference_stage(directory: Path, peptides: set[str], evidence_path: Path, config: dict) -> dict[str, str]:
    if not peptides:
        return {}
    framework_matching.main(
        framework_matching.OverlapConfig(
            an_hits_path=directory / "input.tsv",
            mass_and_bag_evidence_path=evidence_path,
            airr_framework_pairs_path=Path(config["framework_pairs"]),
            output_dir=directory,
            min_total_framework_overlap=config["min_total_framework_overlap"],
            min_overlap_per_bridge_side=config["min_overlap_per_bridge_side"],
            workers=config["framework_workers"],
            ncbi_framework_pairs_path=_ncbi_pairs_path(config),
        )
    )
    remaining = set(read_peptides(directory / "03_non_inferred_airr_peptides.tsv"))
    return dict.fromkeys(peptides - remaining, "inferred_airr")


STAGES = (
    ("airr", _airr_stage),
    ("ncbi", _ncbi_stage),
    ("mmseqs", mmseqs.assign),
    ("inferred_airr", _inference_stage),
)


def run(config: dict) -> None:
    """Run the cascade into a new output directory.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration; the stage reads its ``provenance`` section.
    """
    settings = config["provenance"]
    stage1 = Path(settings["stage1_dir"])
    evidence = stage1 / "01_peptide_mapping_evidence.tsv"
    summary = pd.read_csv(stage1 / "01_canonical_summary.tsv", sep="\t")
    assignments = dict.fromkeys(summary.loc[summary.provenance.eq("canonical"), "peptide"], "canonical")
    residual = set(read_peptides(stage1 / "01_noncanonical_peptides.tsv"))
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "run.log")
    # The framework null reads these pairs even when no peptide reaches framework inference.
    if (ncbi_pairs := _ncbi_pairs_path(settings)) is not None:
        prepare_ncbi_framework_pairs(settings["ncbi_framework"], ncbi_pairs.parent)
    directory = output / "variant_isoform"
    directory.mkdir()
    explained = reference_variants.assign(directory, set(assignments), residual, settings)
    assignments.update(explained)
    residual.difference_update(explained)
    write_tsv_atomic(
        pd.DataFrame(sorted(explained.items()), columns=["peptide", "provenance"]), directory / "assignments.tsv"
    )
    _write_peptides(directory / "residual.tsv", residual)
    logger.info("variant_isoform assigned {}; {} residual peptides", len(explained), len(residual))
    for name, assign in STAGES:
        directory = output / name
        directory.mkdir()
        _write_peptides(directory / "input.tsv", residual)
        current = assign(directory, residual, evidence, settings)
        assignments.update(current)
        residual.difference_update(current)
        write_tsv_atomic(
            pd.DataFrame(sorted(current.items()), columns=["peptide", "provenance"]), directory / "assignments.tsv"
        )
        _write_peptides(directory / "residual.tsv", residual)
        logger.info("{} assigned {}; {} residual peptides", name, len(current), len(residual))
    assignments.update(dict.fromkeys(residual, "unassigned"))
    write_tsv_atomic(
        pd.DataFrame(sorted(assignments.items()), columns=["peptide", "provenance"]), output / "peptide_provenance.tsv"
    )
    _write_peptides(output / "residual.tsv", residual)
    dict2json(
        {
            "order": ["canonical", "variant_isoform", *(name for name, _ in STAGES), "unassigned"],
            "config": settings,
            "categories": dict(Counter(assignments.values())),
            "peptide_count": len(assignments),
        },
        output / "manifest.json",
    )
