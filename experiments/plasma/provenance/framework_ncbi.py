"""Recover CDR-flanking framework pairs from archived, numbered human NCBI domains.

Antibody annotations identify eligible accessions. An accepted H, K or L domain must
have an observed residue at both IMGT positions immediately flanking its CDR.
"""

import csv
import gzip
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from experiments.plasma.imgt import LOCUS_BY_CHAIN, PAIR_COLUMNS, REGIONS
from experiments.plasma.provenance.ncbi_antibody_annotations import is_antibody_annotation


def _paired_regions(domain: dict) -> Iterator[tuple[str, ...]]:
    alignment = [item for item in domain["alignment"] if item["residue"] != "-"]
    boundaries = {item["number"] for item in alignment if not item["insertion"]}
    regions = defaultdict(str)
    for item in alignment:
        regions[item["region"]] += item["residue"]
    for index in (1, 3, 5):
        left, cdr, right = REGIONS[index - 1 : index + 2]
        if left[2] in boundaries and right[1] in boundaries:
            yield domain["locus"], cdr[0], left[0], regions[left[0]], right[0], regions[right[0]]


def prepare_ncbi_framework_pairs(config: dict, output_dir: Path) -> Path:
    """Collect accession, domain and sequence IDs for each literal same-domain pair."""
    selected = defaultdict(set)
    directory = Path(config["directory"])
    with gzip.open(directory / "reference_accessions.tsv.gz", "rt") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if is_antibody_annotation(row["description"]):
                selected[row["sequence_id"]].add(row["accession"])

    pairs = {}
    for path in (directory / "shards" / str(shard) / "numbered_domains.jsonl.gz" for shard in range(config["shards"])):
        with gzip.open(path, "rt") as handle:
            for domain in map(json.loads, handle):
                members = selected.get(domain["sequence_id"])
                if (
                    not members
                    or domain["status"] != "accepted"
                    or domain["domain_class"] != "antibody"
                    or domain["chain_type"] not in LOCUS_BY_CHAIN
                ):
                    continue
                for pair in _paired_regions(domain):
                    accessions, domains, sequences = pairs.setdefault(pair, (set(), set(), set()))
                    accessions.update(members)
                    domains.add(domain["domain_id"])
                    sequences.add(domain["sequence_id"])

    destination = output_dir / "ncbi_framework_pairs.tsv"
    with destination.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow([*PAIR_COLUMNS[:6], "source_accessions", "source_domain_ids", "source_sequence_ids"])
        writer.writerows(
            (*pair, *(json.dumps(sorted(ids)) for ids in values)) for pair, values in sorted(pairs.items())
        )
    return destination
