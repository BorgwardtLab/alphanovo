"""Collect accepted donor BCR precursors without an NCBI match near their median PEP.

The median uses all accepted DIA observations of peptides assigned to the donor AIRR repertoires
that match no human NCBI protein, so the example needs the donors' BCR sequencing. Observations of unmodified
precursors with a same-donor prediction and a CDR-overlapping AIRR alignment that can be displayed
residue by residue are eligible. The ``CANDIDATES_MAX`` eligible observations closest to the
median PEP become candidates, numbered by that distance, then by run and precursor; the alignment
of each peptide is its first read ID. Each candidate's JSON records the literal AIRR span, the DIA
spelling and the PEP percentile among these observations, and its mini report retains the
complete DIA-NN record for the shared Thermo raw extractor, which chooses among the candidates by
their extracted evidence.
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import typer

from experiments.plasma.figures.cdr_candidates import CANDIDATES
from experiments.plasma.imgt import AIRR_REGION_COLUMNS
from experiments.plasma.provenance.airr_inputs import donor_from_run
from experiments.plasma.provenance.provenance_common import load_config

CANDIDATES_MAX = 24


def residue_differences(example: dict) -> list[dict]:
    """Locate the recorded D/N differences without changing either source sequence.

    Parameters
    ----------
    example : dict
        Literal AIRR alignment, matched spelling, half-open peptide coordinates,
        DIA sequence and recorded matching method.

    Returns
    -------
    list of dict
        Literal differing residues with zero-based peptide and AIRR positions.
        I/L differences are omitted because I and L are isobaric.
    """
    sequence, dia = example["alignment_sequence"], example["dia_sequence"]
    start, stop = example["peptide_start"], example["peptide_end"]
    if not 0 <= start < stop <= len(sequence) or stop - start != len(dia):
        raise ValueError("Residue display requires a valid equal-length AIRR span")
    matched = sequence[start:stop]
    if matched != example["matched_spelling"]:
        raise ValueError("Matched spelling must preserve the literal AIRR span")
    differences = [
        {"peptide_offset": offset, "airr_position": start + offset, "airr_residue": airr, "dia_residue": observed}
        for offset, (airr, observed) in enumerate(zip(matched, dia, strict=True))
        if airr.replace("I", "L") != observed.replace("I", "L")
    ]
    if differences and (
        "match_layer" not in example
        or example["match_layer"] != "mass_equivalent"
        or any((row["dia_residue"], row["airr_residue"]) != ("D", "N") for row in differences)
    ):
        raise ValueError("Residue display requires exact/I-L or a recorded DIA D to AIRR N relation")
    return differences


def _regions(record: dict) -> list[dict]:
    offset, regions = 0, []
    sequence = record["sequence"]
    for column in AIRR_REGION_COLUMNS:
        value = record[column]
        residues = "" if pd.isna(value) else str(value).strip().replace(".", "").replace("-", "").upper()
        if sequence[offset : offset + len(residues)] != residues:
            return []
        if residues:
            regions.append(
                {
                    "name": column.removesuffix("_aa").upper().replace("FWR", "FR"),
                    "start": offset,
                    "end": offset + len(residues),
                }
            )
        offset += len(residues)
    return regions if offset == len(sequence) else []


def _cdr_alignment(witness: dict, read: dict, peptide: str) -> dict | None:
    start, end = int(witness["start"]), int(witness["stop"])
    regions = _regions(read)
    overlaps = {
        r["name"].upper(): min(end, r["end"]) - max(start, r["start"])
        for r in regions
        if r["name"].startswith("CDR") and start < r["end"] and r["start"] < end
    }
    if not overlaps:
        return None
    example = {
        "cdr": max(overlaps, key=overlaps.__getitem__),
        "locus": read["locus"],
        "sequence_id": read["sequence_id"],
        "alignment_sequence": read["sequence"],
        "regions": regions,
        "peptide_start": start,
        "peptide_end": end,
        "dia_sequence": peptide,
        "matched_spelling": witness["matched_sequence"],
        "match_layer": witness["method"],
    }
    try:
        residue_differences(example)
    except ValueError:
        return None
    return example


def _alignments(directory: Path, donor: str, peptides: set[str]) -> dict[str, dict]:
    witnesses = defaultdict(list)
    for chunk in pd.read_csv(
        directory / "witnesses" / f"{donor}.sequence_alignment_aa.tsv.gz",
        sep="\t",
        keep_default_na=False,
        chunksize=100_000,
    ):
        selected = chunk.loc[chunk.airr_donor.eq(donor) & chunk.peptide.isin(peptides)]
        for row in selected.to_dict("records"):
            witnesses[Path(row["source_fasta"]).with_suffix(".records.parquet")].append(row)
    alignments = {}
    for source, rows in witnesses.items():
        matches = pd.DataFrame(rows)
        reads = pd.read_parquet(
            source,
            filters=[("name", "in", matches.accession.unique().tolist())],
            columns=["name", "sequence", "sequence_id", "locus", *AIRR_REGION_COLUMNS],
        )
        by_accession = matches.groupby("accession")
        for read in reads.to_dict("records"):
            for hit in by_accession.get_group(read["name"]).to_dict("records"):
                peptide = hit["peptide"]
                alignment = _cdr_alignment(hit, read, peptide)
                if alignment is not None and (
                    peptide not in alignments or alignment["sequence_id"] < alignments[peptide]["sequence_id"]
                ):
                    alignments[peptide] = alignment
    return alignments


def run(config: dict) -> None:
    """Write each candidate precursor, its alignment and its mini report for raw extraction."""
    directory = Path(config["figure_inputs_dir"]) / "selected_evidence"
    pep_dir = Path(config["figure_inputs_dir"]) / "pep_distribution"
    hits = pd.read_csv(
        pep_dir / "accepted_hits.tsv.gz",
        sep="\t",
        float_precision="round_trip",
        usecols=["Run", "Precursor.Id", "PEP", "provenance", "peptide"],
    )
    ncbi = pd.read_csv(Path(config["provenance"]["output_dir"]) / "ncbi" / "matches.tsv", sep="\t", usecols=["peptide"])
    direct = hits.loc[hits.provenance.eq("airr") & ~hits.peptide.isin(ncbi.peptide)]
    direct = direct.assign(
        pep_percentile=100 * direct.PEP.rank(pct=True), median_distance=(direct.PEP - direct.PEP.median()).abs()
    )[["Run", "Precursor.Id", "pep_percentile", "median_distance"]]
    report = Path(config["projection"]["report_path"])
    selected = pd.read_parquet(
        report,
        filters=[
            ("Run", "in", direct.Run.unique().tolist()),
            ("Precursor.Id", "in", direct["Precursor.Id"].unique().tolist()),
        ],
    )
    eligible = selected.merge(direct, on=["Run", "Precursor.Id"], validate="one_to_one")
    eligible = eligible.loc[
        eligible["Precursor.Charge"].ge(2) & eligible["Modified.Sequence"].eq(eligible["Stripped.Sequence"])
    ].copy()
    eligible["donor"] = eligible.Run.map(donor_from_run)
    evidence = pd.read_csv(
        Path(config["projection"]["output_dir"]) / "01_peptide_mapping_evidence.tsv",
        sep="\t",
        usecols=["peptide", "prediction_donors"],
    )
    owners = evidence.assign(donor=evidence.prediction_donors.map(json.loads)).explode("donor")
    eligible = eligible.merge(
        owners[["peptide", "donor"]],
        left_on=["Stripped.Sequence", "donor"],
        right_on=["peptide", "donor"],
        validate="many_to_one",
    )
    matching = Path(config["provenance"]["airr_matching_dir"])
    alignments = {
        (donor, peptide): alignment
        for donor, group in eligible.groupby("donor")
        for peptide, alignment in _alignments(matching, donor, set(group.peptide)).items()
    }
    rows = [
        (row, alignments[row["donor"], row["peptide"]])
        for row in eligible.sort_values(["median_distance", "Run", "Precursor.Id"]).to_dict("records")
        if (row["donor"], row["peptide"]) in alignments
    ][:CANDIDATES_MAX]
    if not rows:
        raise ValueError("No Direct IG observation has an eligible own-donor CDR alignment")
    (directory / CANDIDATES).mkdir(parents=True)
    for index, (row, alignment) in enumerate(rows):
        candidate = directory / CANDIDATES / f"{index:02d}"
        candidate.mkdir()
        example = {
            **alignment,
            "donor": row["donor"],
            "dia_run": row["Run"],
            "raw": str(Path(config["mass_spectrometry"]["dia"]["directory"]) / (row["Run"] + ".raw")),
            "dia_pep": row["PEP"],
            "dia_pep_percentile": row["pep_percentile"],
            "dia_charge": row["Precursor.Charge"],
        }
        (candidate / "example.json").write_text(json.dumps(example, indent=2) + "\n")
        selected.loc[selected.Run.eq(row["Run"]) & selected["Precursor.Id"].eq(row["Precursor.Id"])].to_parquet(
            candidate / "mini_report.parquet", index=False
        )


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Collect the CDR example candidates from the completed PEP, projection and matching stages."""
    run(load_config(config_path))


if __name__ == "__main__":
    typer.run(main)
