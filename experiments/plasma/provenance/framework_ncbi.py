"""Extract literal, same-domain framework witnesses from configured NCBI numbering."""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from Bio.SeqIO.FastaIO import SimpleFastaParser

from alphanovo.constants.imgt import REGIONS
from experiments.plasma.provenance.ncbi_antibody_annotations import classify_annotation

LOCUS_BY_CHAIN = {"H": "IGH", "K": "IGK", "L": "IGL"}


def _layout(config: dict) -> tuple[list[str], list[Path], Path, Path]:
    value = config
    reference = Path(value["reference_fasta"]).resolve()
    accessions = Path(value["reference_accessions_path"]).resolve()
    caches = [Path(name).resolve() for name in value["numbering_files"]]
    if not caches:
        raise ValueError("NCBI coverage configuration contains no numbered domain files")
    inputs = [str(reference), str(accessions), *(str(path) for path in caches)]
    return inputs, caches, accessions, reference


def ncbi_framework_inputs(config: dict) -> list[str]:
    """List configured files consumed by NCBI framework extraction.

    Parameters
    ----------
    config : dict
        Reference, accession and numbering paths from the analysis configuration.

    Returns
    -------
    list[str]
        Absolute paths used to recover literal, same-domain framework pairs.
    """
    return _layout(config)[0]


def _annotations(path: Path, counts: Counter) -> dict:
    selected = defaultdict(set)
    columns = ("sequence_id", "accession", "description")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError("Unexpected reference-accession schema")
        for row in reader:
            if (
                set(row) != set(columns)
                or any(value is None for value in row.values())
                or not re.fullmatch("[a-f0-9]{64}", row["sequence_id"])
                or not row["accession"]
            ):
                raise ValueError("Invalid NCBI accession identity")
            accepted, reason = classify_annotation(row["description"])
            counts["annotation_records"] += 1
            counts[f"annotation_reason:{reason}"] += 1
            if accepted:
                selected[row["sequence_id"]].add((row["accession"], row["description"]))
                counts["annotation_selected_records"] += 1
    return dict(selected)


def _reference_sequences(path: Path, selected: dict) -> dict[str, str]:
    remaining = {key: set(members) for key, members in selected.items()}
    sequences = {}
    with path.open() as handle:
        for header, raw_sequence in SimpleFastaParser(handle):
            sequence = raw_sequence.upper()
            key = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            if key not in remaining:
                continue
            accession, _, description = header.partition(" ")
            member = (accession, description.replace("\t", " "))
            if member in remaining[key]:
                remaining[key].remove(member)
                sequences[key] = sequence
                if not remaining[key]:
                    del remaining[key]
    if remaining:
        raise ValueError("Selected accession/description/sequence identity absent from original FASTA")
    return sequences


def _validate_domain(row: dict, sequence: str) -> dict[str, str]:
    """Check the persisted validate_numbering contract without loading ANARCII."""
    identifier = row["domain_id"]
    start = row["query_start"]
    if type(start) is not int or start < 0 or row["error"] or not row["alignment"]:
        raise ValueError(f"Invalid accepted domain numbering: {identifier}")
    index, previous, seen = start, 0, set()
    regions = defaultdict(list)
    reconstructed = []
    for item in row["alignment"]:
        number, insertion, residue = item["number"], item["insertion"], item["residue"]
        if (
            type(number) is not int
            or not 1 <= number <= 128
            or number < previous
            or not isinstance(insertion, str)
            or insertion != insertion.strip()
            or re.fullmatch("[A-Z]*", insertion) is None
        ):
            raise ValueError(f"Invalid IMGT coordinate: {identifier}")
        coordinate = f"{number}{insertion}"
        region = next(name for name, left, right in REGIONS if left <= number <= right)
        if (
            coordinate in seen
            or item["coordinate"] != coordinate
            or item["region"] != region
            or not isinstance(residue, str)
            or re.fullmatch("[ACDEFGHIKLMNPQRSTVWXY-]", residue) is None
            or item["target_index"] != (None if residue == "-" else index)
        ):
            raise ValueError(f"Invalid cached numbering alignment: {identifier}")
        seen.add(coordinate)
        previous = number
        if residue != "-":
            regions[region].append(residue)
            reconstructed.append(residue)
            index += 1
    numbered = "".join(reconstructed)
    if (
        numbered != row["numbered_sequence"]
        or sequence[start:index] != numbered
        or row["numbered_end_exclusive"] != index
    ):
        raise ValueError(f"Cached numbering does not reconstruct original sequence: {identifier}")
    return {name: "".join(residues) for name, residues in regions.items()}


def _domain_rows(caches: list[Path]) -> Iterator[dict]:
    seen = set()
    required = {
        "sequence_id",
        "domain_id",
        "status",
        "domain_class",
        "chain_type",
        "locus",
        "error",
        "alignment",
        "query_start",
        "numbered_end_exclusive",
        "numbered_sequence",
    }
    for path in caches:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if not isinstance(row, dict) or not required <= row.keys():
                    raise ValueError(f"Incomplete cached domain schema: {path}")
                key, identifier = row["sequence_id"], row["domain_id"]
                if (
                    not isinstance(key, str)
                    or not re.fullmatch("[a-f0-9]{64}", key)
                    or not isinstance(identifier, str)
                    or not re.fullmatch(re.escape(key) + r"(?:-[1-9][0-9]*)?", identifier)
                    or identifier in seen
                ):
                    raise ValueError(f"Invalid or duplicate cached domain identity: {identifier}")
                seen.add(identifier)
                yield row


def _paired_regions(domain: dict, sequence: str, counts: Counter) -> Iterator[tuple[str, ...]]:
    locus = LOCUS_BY_CHAIN[domain["chain_type"]]
    if domain["locus"] != locus:
        raise ValueError(f"Cached domain locus disagrees with chain: {domain['domain_id']}")
    regions = _validate_domain(domain, sequence)
    boundaries = {item["number"] for item in domain["alignment"] if item["residue"] != "-" and not item["insertion"]}
    for cdr, left, right, left_edge, right_edge in (
        ("CDR1", "FR1", "FR2", 26, 39),
        ("CDR2", "FR2", "FR3", 55, 66),
        ("CDR3", "FR3", "FR4", 104, 118),
    ):
        if left_edge not in boundaries or right_edge not in boundaries:
            counts[f"pairs_excluded_missing_boundary:{cdr}"] += 1
            continue
        counts["same_domain_pair_witnesses"] += 1
        yield locus, cdr, left, regions[left], right, regions[right]


def prepare_ncbi_framework_pairs(config: dict, reference_fasta: Path, output_dir: Path) -> Path:
    """Prepare a literal NCBI framework-pair library from configured inputs.

    Parameters
    ----------
    config : dict
        Reference, accession and numbering paths from the analysis configuration.
    reference_fasta : pathlib.Path
        Original NCBI reference path.
    output_dir : pathlib.Path
        Destination for the pair TSV and its paths, policy and summary counts.

    Returns
    -------
    pathlib.Path
        Absolute path to ``ncbi_framework_pairs.tsv``. Membership columns are
        sorted JSON string arrays. Every pair comes from one validated domain;
        equal literal pairs within a locus/CDR union their qualifying witnesses.

    Raises
    ------
    ValueError
        The configured reference path or accepted numbering is inconsistent.

    Notes
    -----
    Only observed residues are retained. Ungapped residues at IMGT 26/39, 55/66,
    or 104/118 must be present to establish the corresponding CDR-facing edges.
    Outer framework truncations are retained as literal partial regions, never
    padded. Neither NCBI frequencies nor donor/read counts are inferred.
    """
    inputs, caches, accession_table, reference = _layout(config)
    if reference_fasta.resolve() != reference:
        raise ValueError("Supplied reference FASTA differs from the configured original reference")
    output_dir = output_dir.resolve()
    output_names = (
        "ncbi_framework_pairs.tsv",
        "ncbi_framework_manifest.json",
    )
    if any(str(output_dir / name) in inputs for name in output_names):
        raise ValueError("Framework outputs must not overwrite consumed source files")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    columns = (
        "locus",
        "cdr",
        "left_framework_region",
        "left_sequence_aa",
        "right_framework_region",
        "right_sequence_aa",
        "source_accessions",
        "source_domain_ids",
        "source_sequence_ids",
    )
    selected = _annotations(accession_table, counts)
    sequences = _reference_sequences(reference, selected)
    pairs = {}
    for domain in _domain_rows(caches):
        counts["domains_total"] += 1
        key = domain["sequence_id"]
        members = sorted({accession for accession, _ in selected.get(key, ())})
        chosen = []
        if domain["status"] != "accepted":
            reason = "excluded_status:" + str(domain["status"])
        elif domain["domain_class"] != "antibody" or domain["chain_type"] not in LOCUS_BY_CHAIN:
            reason = "excluded_non_antibody_domain"
        elif not members:
            reason = "excluded_no_accepted_annotation"
        else:
            for pair in _paired_regions(domain, sequences[key], counts):
                witnesses = pairs.setdefault(pair, (set(), set(), set()))
                witnesses[0].update(members)
                witnesses[1].add(domain["domain_id"])
                witnesses[2].add(key)
                chosen.append(pair[1])
            reason = "selected" if chosen else "excluded_missing_cdr_facing_boundaries"
        counts[f"domain_reason:{reason}"] += 1
    destination = output_dir / output_names[0]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(
            (*pair, *(json.dumps(sorted(values)) for values in memberships))
            for pair, memberships in sorted(pairs.items())
        )
    counts["unique_framework_pairs"] = len(pairs)
    receipt = {
        "kind": "ncbi_framework_pairs",
        "schema_version": 1,
        "columns": columns,
        "inputs": inputs,
        "outputs": list(output_names[:-1]),
        "scope": (
            "Previously peptide-matched NCBI proteins in the supplied numbering cache, restricted to explicitly "
            "antibody/IG-annotated accessions and accepted antibody-classified H/K/L domains. This is not an "
            "exhaustive germline or common-framework catalog; no frequency cutoff or NCBI donor/read count is used."
        ),
        "summary": dict(sorted(counts.items())),
        "selection": {
            "domains": "status=accepted, domain_class=antibody, chain_type=H/K/L; original numbered slice reconstructed",
            "accessions": "Existing ncbi_antibody_annotations.classify_annotation; only explicitly accepted aliases retained",
            "boundaries": "Non-gap, non-insertion IMGT residues at 26/39, 55/66, 104/118; retain literal observed region residues",
            "pairing": "Same domain only; deduplicate literal pair within locus/CDR and union source memberships",
            "identity": "Original uppercase FASTA sequence SHA256, exact accession/description membership, literal I/L preserved",
        },
    }
    (output_dir / output_names[1]).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return destination
