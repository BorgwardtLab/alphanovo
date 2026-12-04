"""Select matched human NCBI proteins for antibody domain numbering.

Scan each distinct complete sequence once with the accepted peptide relation.
Keep all accession aliases and all compatible spans for each matched protein.
"""

import csv
import gzip
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from alphanovo.utils.dia_report import DIAReportPolicy, read_accepted_report
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions
from experiments.plasma.provenance.provenance_common import (
    PeptideMappingEvidence,
    load_config,
    mass_equivalent_sequences,
    read_mapping_evidence,
    sequence_id,
)
from experiments.plasma.provenance.sequence_relation import scan_fastas

app = typer.Typer()


def run(config: dict) -> None:
    """Build the matched NCBI sequence and accession tables from configured snapshot inputs.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration; the stage reads its ``ncbi_archive`` section.
    """
    settings = config["ncbi_archive"]
    report = read_accepted_report(
        Path(settings["report_path"]), DIAReportPolicy(**settings["acceptance_policy"]), ["Stripped.Sequence"]
    )
    peptides = set(report["Stripped.Sequence"])
    evidence_path = Path(settings["evidence_path"])
    summary = pd.read_csv(
        evidence_path.parent / "01_canonical_summary.tsv", sep="\t", usecols=["peptide", "provenance"]
    )
    canonical = peptides.intersection(summary.loc[summary.provenance.eq("canonical"), "peptide"])
    evidence = read_mapping_evidence(evidence_path, tuple(peptides - canonical))
    options = MassEquivalentSearchOptions(
        max_substitutions=settings["mass_equiv_max_substitutions"],
        include_exact=True,
        carbamidomethyl_amines=settings["carbamidomethyl_amines"],
    )
    for peptide, sequences in mass_equivalent_sequences(tuple(sorted(canonical)), {}, options).items():
        evidence[peptide] = PeptideMappingEvidence(tuple(sorted(sequences)), (), ())
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    unique = output / "unique_sequences.fasta"
    seen = set()
    with (
        unique.open("w") as fasta,
        gzip.open(output / "reference_accessions.tsv.gz", "wt") as handle,
    ):
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["sequence_id", "accession", "description"])
        for header, raw in read_fasta_records(settings["reference_fasta"]):
            sequence = raw.upper()
            key = sequence_id(sequence)
            accession, _, description = header.partition(" ")
            writer.writerow([key, accession, description.replace("\t", " ")])
            if key not in seen:
                fasta.write(f">{key}\n{sequence}\n")
                seen.add(key)
    matches = output / "matches.tsv"
    scan_fastas(evidence, [unique], matches, settings["workers"])
    matched = set(pd.read_csv(matches, sep="\t", usecols=["sequence_id"]).sequence_id)
    with (output / "matched_sequences.fasta").open("w") as fasta:
        for key, sequence in read_fasta_records(unique):
            if key in matched:
                fasta.write(f">{key}\n{sequence}\n")
    unique.unlink()


@app.command()
def main(config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Build the matched NCBI tables from a plasma configuration file."""
    run(load_config(config_path))


if __name__ == "__main__":
    app()
