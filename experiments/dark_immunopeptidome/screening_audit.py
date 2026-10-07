"""Export MPNST selection provenance without conflating artifact generations."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import pyarrow.dataset as ds
import typer

app = typer.Typer()
WELLS = ("C7", "C8", "C9", "C10", "C11", "C12", "D1", "D2")
SHARED_INPUT_ROOT = Path("/fs/pool/pool-mann-projects").resolve()


def normalized(sequence: str) -> str:
    """Normalize a peptide for the producer's I/L comparison."""
    assert isinstance(sequence, str)
    result = sequence.upper().replace("L", "I")
    if not result or set(result) - set("ACDEFGHIKMNPQRSTVWY"):
        raise ValueError(f"Invalid unmodified peptide: {sequence!r}")
    assert len(result) == len(sequence)
    return result


def input_receipt(path: Path) -> dict:
    """Bind a read-only input to its content and filesystem identity."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    stat = path.stat()
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "size": stat.st_size}


def reject_source_output(output: Path, inputs: list[Path]) -> None:
    """Keep audit outputs outside shared inputs, including symlink aliases."""
    destination = output.resolve()
    if destination.is_relative_to(SHARED_INPUT_ROOT):
        raise ValueError("Shared data are read-only; choose an output in your worktree")
    for source in inputs:
        if destination.is_relative_to(source.resolve().parent):
            raise ValueError(f"Output would write inside an input directory: {source.parent}")


def manifest_records(manifest: Path) -> list[dict]:
    """Retain original and emitted identities and recorded bag evidence."""
    entries = json.loads(manifest.read_text())
    records = []
    for identifier, entry in entries.items():
        if entry["class"] not in {"novel", "noncanonical"}:
            raise ValueError(f"Unexpected appended class: {entry['class']}")
        if set(entry["samples"]) - set(WELLS):
            raise ValueError(f"Manifest contains non-MPNST samples: {identifier}")
        records.append(
            {
                "identifier": identifier,
                "original": normalized(entry["predicted_sequence"]),
                "emitted": normalized(entry["sequence"]),
                "class": entry["class"],
                "noncanonical_layer": entry["noncanonical_layer"],
                "bag_pattern": entry["bag_pattern"],
                "n_bagged_spectra": entry["n_bagged_spectra"],
                "n_spectra": entry["n_spectra"],
                "samples": ";".join(sorted(entry["samples"])),
            }
        )
    assert len({record["identifier"] for record in records}) == len(records)
    if not records:
        raise ValueError("No appended manifest records")
    return records


def verify_fasta(fasta: Path, records: list[dict]) -> None:
    """Check every appended record against the FASTA actually searched."""
    expected = {record["identifier"]: record["emitted"] for record in records}
    observed = {}
    identifier = None
    sequence = []
    with fasta.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if identifier in expected:
                    observed[identifier] = normalized("".join(sequence))
                header = line[1:].strip().split()[0]
                fields = header.split("|")
                identifier = fields[1] if len(fields) == 3 and fields[0] == "a" else header
                if identifier.startswith("alphanovo") and identifier not in expected:
                    raise ValueError(f"Unrecorded appended FASTA identifier: {identifier}")
                if identifier in observed:
                    raise ValueError(f"Duplicate appended FASTA identifier: {identifier}")
                sequence = []
            elif identifier in expected:
                sequence.append(line.strip())
    if identifier in expected:
        observed[identifier] = normalized("".join(sequence))
    if observed != expected:
        raise ValueError("Manifest and searched FASTA appended identities disagree")


def detection_counts(detections: Path, records: list[dict]) -> dict:
    """Separate accepted appended sequences, source exclusions and folded support."""
    emitted = {record["emitted"] for record in records}
    counts = Counter()
    categories = Counter()
    seen = set()
    with detections.open() as handle:
        for row in csv.DictReader(handle):
            peptide = normalized(row["peptide"])
            if peptide in seen:
                raise ValueError(f"Duplicate I/L-equivalent accepted peptide: {peptide}")
            seen.add(peptide)
            population, origin = row["population"], row["origin"]
            counts[f"{population}:{origin}"] += 1
            if origin == "alphanovo":
                counts["accepted_appended_intact" if peptide in emitted else "accepted_appended_shorter"] += 1
            if population == "Noncanonical":
                categories[row["category"]] += 1
    return {"population_origin_counts": dict(counts), "analysis_population_categories": dict(categories)}


def later_candidate_counts(candidate_table: Path, records: list[dict]) -> dict:
    """Compare a later export explicitly; mismatched identities do not certify the paper."""
    columns = ["sample", "spec_idx", "peptide", "penalised", "spectrum_verdict", "appended_sequence"]
    predicate = ds.field("sample").isin(WELLS) & ds.field("participates")
    frame = ds.dataset(candidate_table, format="parquet").to_table(columns=columns, filter=predicate).to_pandas()
    spectra = frame[["sample", "spec_idx", "spectrum_verdict"]].drop_duplicates()
    if spectra.duplicated(["sample", "spec_idx"]).any():
        raise ValueError("Spectrum verdict changes among sibling candidate rows")
    current = {record["emitted"] for record in records}
    later = {normalized(sequence) for sequence in frame.appended_sequence if sequence}
    return {
        "role": "later generation comparison; never substitutes for the manuscript selection experiment",
        "participating_rows": len(frame),
        "participating_spectra": len(spectra),
        "original_normalized_parents": frame.peptide.nunique(),
        "penalised_sibling_rows": int(frame.penalised.sum()),
        "spectrum_verdicts": spectra.spectrum_verdict.value_counts().to_dict(),
        "emitted_sequences": len(later),
        "manuscript_only_sequences": sorted(current - later),
        "later_only_sequences": sorted(later - current),
        "shared_sequences": len(current & later),
        "same_emitted_set": current == later,
        "can_replace_manuscript_screening_counts": False,
    }


def export_audit(manifest: Path, fasta: Path, detections: Path, output: Path, candidate_table: Path | None) -> dict:
    """Verify searched candidates and export lineage and missing-stage evidence.

    Parameters
    ----------
    manifest, fasta, detections : pathlib.Path
        Existing selection manifest, searched FASTA and accepted population table.
    output : pathlib.Path
        Writable directory outside all input directories.
    candidate_table : pathlib.Path or None
        Optional later-generation export, used only for an explicit comparison.

    Returns
    -------
    dict
        Counts and input receipts; screening exclusions remain unmeasured without their producer.
    """
    inputs = [manifest, fasta, detections]
    if candidate_table is not None:
        inputs.append(candidate_table)
    reject_source_output(output, inputs)
    records = manifest_records(manifest)
    verify_fasta(fasta, records)
    summary = {
        "unit": "distinct I/L-normalized unmodified sequences; spectrum support is separately recorded",
        "manifest_records": len(records),
        "original_parents": len({record["original"] for record in records}),
        "emitted_sequences": len({record["emitted"] for record in records}),
        "classes": dict(Counter(record["class"] for record in records)),
        "noncanonical_match_layers": dict(Counter(record["noncanonical_layer"] or "unexplained" for record in records)),
        "records_with_bag_evidence": sum(record["bag_pattern"] is not None for record in records),
        "missing_evidence": [
            "Original manuscript screening exclusions and overlapping row-level matching witnesses",
            "Truth labels for genuine additional sequences discarded by reference compatibility",
        ],
        "detections": detection_counts(detections, records),
        "inputs": [input_receipt(path) for path in inputs],
    }
    if candidate_table is not None:
        summary["later_generation_comparison"] = later_candidate_counts(candidate_table, records)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "selected_candidate_lineage.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


@app.command()
def main(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    fasta: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    detections: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option(file_okay=False)],
    candidate_table: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Audit existing inputs; do not regenerate selection or change scientific thresholds."""
    export_audit(manifest, fasta, detections, output, candidate_table)


if __name__ == "__main__":
    app()
