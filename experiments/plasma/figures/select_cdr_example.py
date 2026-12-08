"""Write the donor BCR observation that Figure 4 illustrates, with its own-donor CDR alignment.

``figure4.cdr_example`` names the observation by DIA run and precursor. It must be an accepted
observation of a peptide assigned to the donor AIRR repertoires with an alignment in the run's own
donor that overlaps a CDR and can be displayed residue by residue; the alignment is the peptide's
first read ID. ``example.json`` records the literal AIRR span, the DIA spelling and the PEP
percentile among all accepted observations of peptides assigned to the donor AIRR repertoires, and
the mini report retains the complete DIA-NN record for the shared Thermo raw extractor.
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import typer

from experiments.plasma.imgt import AIRR_REGION_COLUMNS, REGIONS
from experiments.plasma.provenance.airr_inputs import donor_from_run
from experiments.plasma.provenance.provenance_common import load_config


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
    for (name, _, _), column in zip(REGIONS, AIRR_REGION_COLUMNS, strict=True):
        value = record[column]
        residues = "" if pd.isna(value) else str(value).strip().replace(".", "").replace("-", "").upper()
        if sequence[offset : offset + len(residues)] != residues:
            return []
        if residues:
            regions.append(
                {
                    "name": name,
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
    """Write the named precursor, its alignment and its mini report for raw extraction."""
    directory = Path(config["figure_inputs_dir"]) / "selected_evidence"
    named = config["figure4"]["cdr_example"]
    hits = pd.read_csv(
        Path(config["figure_inputs_dir"]) / "pep_distribution" / "accepted_hits.tsv.gz",
        sep="\t",
        float_precision="round_trip",
        usecols=["Run", "Precursor.Id", "PEP", "provenance", "peptide"],
    )
    direct = hits.loc[hits.provenance.eq("airr")]
    direct = direct.assign(pep_percentile=100 * direct.PEP.rank(pct=True))
    observations = direct.loc[direct.Run.eq(named["run"]) & direct["Precursor.Id"].eq(named["precursor"])]
    if len(observations) != 1:
        raise ValueError(f"{named['precursor']} in {named['run']} is not one accepted donor BCR observation")
    observation = observations.iloc[0]
    selected = pd.read_parquet(
        Path(config["projection"]["report_path"]),
        filters=[("Run", "==", named["run"]), ("Precursor.Id", "==", named["precursor"])],
    )
    donor = donor_from_run(named["run"])
    alignments = _alignments(Path(config["provenance"]["airr_matching_dir"]), donor, {observation.peptide})
    if observation.peptide not in alignments:
        raise ValueError(f"{observation.peptide} has no displayable CDR alignment in the repertoire of {donor}")
    example = {
        **alignments[observation.peptide],
        "donor": donor,
        "dia_run": named["run"],
        "raw": str(Path(config["mass_spectrometry"]["dia"]["directory"]) / (named["run"] + ".raw")),
        "dia_pep": float(observation.PEP),
        "dia_pep_percentile": float(observation.pep_percentile),
        "dia_charge": int(selected["Precursor.Charge"].iloc[0]),
    }
    directory.mkdir(parents=True)
    (directory / "example.json").write_text(json.dumps(example, indent=2) + "\n")
    selected.to_parquet(directory / "mini_report.parquet", index=False)


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Write the CDR example from the completed PEP, projection and matching stages."""
    run(load_config(config_path))


if __name__ == "__main__":
    typer.run(main)
