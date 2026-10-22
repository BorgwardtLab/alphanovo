"""Annotate retained source matches and export the source-filtered candidate shortlist."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import typer
from loguru import logger

DEFAULT_PACKAGE = Path("/fs/pool/pool-mann-projects/Lebedev/dark/shared/beam10_window_bags_merged")
GENERA = ("Phyllobacterium", "Bradyrhizobium", "Afipia", "Microvirga", "Ralstonia")
ANNOTATIONS = ("source_screened", "source_matches", "shortlist_eligible")
DEFAULT_BLAST = Path("/fs/pool/pool-mann-projects/Lebedev/dark/shared/beam10_window_bags_novel_blast")
DEFAULT_METADATA = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations/reference/genomes-all_metadata.tsv"
)


def read_rows(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a delimited table, preserving string values."""
    csv.field_size_limit(sys.maxsize)
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_rows(path: Path, columns: list[str], rows: list[dict], delimiter: str = ",") -> None:
    """Write a table with a fixed column order."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def _query_variants(query_map: Path, expected: dict[str, str]) -> tuple[dict, dict]:
    """Read the recorded mass-equivalent queries and verify both seed populations."""
    queries = defaultdict(list)
    seeds = {}
    with query_map.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            depth = int(row["depth"])
            if depth not in (0, 1):
                raise ValueError("Bacterial query depths differ from the recorded depth-1 screen")
            queries[row["qseqid"]].append((row["accession"], row["direction"], depth))
            if depth == 0:
                seeds[(row["accession"], row["direction"])] = row["sequence"]
    for direction in ("forward", "reverse"):
        observed = {accession: sequence for (accession, side), sequence in seeds.items() if side == direction}
        required = (
            expected
            if direction == "forward"
            else {accession: sequence[::-1] for accession, sequence in expected.items()}
        )
        if observed != required:
            raise ValueError(f"{direction} bacterial queries differ from the source-screen population")
    return dict(queries), seeds


def _bacterial_matches(
    query_map: Path, hit_paths: list[Path], metadata: Path, expected: dict[str, str]
) -> tuple[list[dict], set[str]]:
    """Keep every matched target genus and record genomes outside the taxonomy coverage."""
    if not hit_paths:
        raise FileNotFoundError("No retained UHGP hit tables supplied")
    queries, seeds = _query_variants(query_map, expected)
    with metadata.open() as handle:
        lineage = {row["Genome"]: row["Lineage"] for row in csv.DictReader(handle, delimiter="\t")}
    eligible = {
        genome
        for genome, taxon in lineage.items()
        if {part.removeprefix("g__") for part in taxon.split(";") if part.startswith("g__")}.intersection(GENERA)
    }
    matches = set()
    unmapped_genomes = set()
    for path in hit_paths:
        with path.open() as handle:
            for line in handle:
                query, mismatches, _count, names = line.rstrip("\n").split("\t")
                if int(mismatches) != 0:
                    continue
                entries = queries[query]
                for protein in names.split(","):
                    genome = protein.split("_")[0]
                    if genome not in lineage:
                        unmapped_genomes.add(genome)
                        continue
                    if genome in eligible:
                        for accession, direction, depth in entries:
                            matches.add((accession, direction, depth, protein))
    rows = [
        {
            "accession": accession,
            "sequence": seeds[(accession, direction)],
            "direction": direction,
            "min_substitutions": depth,
            "protein": protein,
            "taxonomic_lineage": lineage[protein.split("_")[0]],
        }
        for accession, direction, depth, protein in sorted(matches)
    ]
    return rows, unmapped_genomes


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _reference_gap_matches(path: Path, expected: dict[str, str]) -> list[dict]:
    """Retain the recorded bovine and construct matches for the verified source population."""
    evidence = []
    for row in read_rows(path, "\t"):
        if row["direction"] != "forward":
            continue
        assert row["sequence"] == expected[row["accession"]]
        for track, source in (("constructs", "construct / viral protein"), ("bovine_proteome", "bovine proteome")):
            if not row[track]:
                continue
            depth, proteins = row[track].split(":", 1)
            depth = int(depth.removeprefix("depth"))
            assert 0 <= depth <= 2
            evidence.append(
                {
                    "accession": row["accession"],
                    "sequence": row["sequence"],
                    "source": source,
                    "match_type": "exact_IL_equivalent" if depth == 0 else "mass_equivalent",
                    "min_substitutions": depth,
                    "max_substitutions_searched": 2,
                    "protein_examples": proteins,
                    "taxonomic_lineage": "",
                    "evidence_table": "reference_gap_per_group.tsv",
                }
            )
    return evidence


def _bacterial_evidence(bacterial: list[dict]) -> list[dict]:
    """Summarize each forward group's least-substituted bacterial source matches."""
    groups = defaultdict(list)
    for row in bacterial:
        if row["direction"] == "forward":
            groups[row["accession"]].append(row)
    evidence = []
    for accession, matches in sorted(groups.items()):
        depth = min(row["min_substitutions"] for row in matches)
        best = [row for row in matches if row["min_substitutions"] == depth]
        evidence.append(
            {
                "accession": accession,
                "sequence": best[0]["sequence"],
                "source": "Phyllobacterium / Rhizobiales",
                "match_type": "exact_IL_equivalent" if depth == 0 else "mass_equivalent",
                "min_substitutions": depth,
                "max_substitutions_searched": 1,
                "protein_examples": ";".join(sorted({row["protein"] for row in best})),
                "taxonomic_lineage": " | ".join(sorted({row["taxonomic_lineage"] for row in best})),
                "evidence_table": "bacterial_source_hits.tsv",
            }
        )
    return evidence


def main(
    package: Path = typer.Option(DEFAULT_PACKAGE),
    analysis: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = Path("results/beam10_window_bags_source_matches"),
    blast_root: Path = typer.Option(DEFAULT_BLAST, exists=True, file_okay=False),
    uhgp_metadata: Path = typer.Option(DEFAULT_METADATA, exists=True, dir_okay=False),
) -> None:
    """Preserve original evidence and exclude named-source matches from follow-up."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "source_matches.log")
    groups = read_rows(package / "appended_groups.csv")
    original_columns = [name for name in groups[0] if name not in ANNOTATIONS]
    original = [{name: row[name] for name in original_columns} for row in groups]
    by_accession = {row["accession"]: row for row in groups}
    blast = {
        row["accession"]: row for row in read_rows(analysis / "per_peptide.tsv", "\t") if row["direction"] == "forward"
    }
    screened = {row["accession"] for row in groups if row["class"] == "novel" and int(row["n_plates_confirmed"]) > 0}
    assert set(blast) == screened, "Source-screen query set differs from the current confirmed novel groups"
    assert all(blast[a]["sequence"] == by_accession[a]["sequence"] for a in screened)
    expected = {accession: by_accession[accession]["sequence"] for accession in screened}
    evidence = _reference_gap_matches(analysis / "reference_gap_per_group.tsv", expected)
    query_map = blast_root / "queries/query_map.tsv"
    hit_paths = sorted((blast_root / "reduced/uhgp100").glob("*.tsv"))
    input_hashes = {
        str(path): _digest(path)
        for path in (
            package / "appended_groups.csv",
            analysis / "per_peptide.tsv",
            analysis / "reference_gap_per_group.tsv",
            query_map,
            uhgp_metadata,
            *hit_paths,
        )
    }
    bacterial, unmapped_genomes = _bacterial_matches(query_map, hit_paths, uhgp_metadata, expected)
    write_rows(
        output_dir / "bacterial_unmapped_genomes.tsv",
        ["Genome"],
        [{"Genome": genome} for genome in sorted(unmapped_genomes)],
        delimiter="\t",
    )
    if unmapped_genomes:
        logger.warning("{} matched UHGP genomes lack taxonomy; their source remains unassigned", len(unmapped_genomes))
    write_rows(
        output_dir / "bacterial_source_hits.tsv",
        ["accession", "sequence", "direction", "min_substitutions", "protein", "taxonomic_lineage"],
        bacterial,
        delimiter="\t",
    )
    evidence.extend(_bacterial_evidence(bacterial))
    evidence.sort(key=lambda row: (row["accession"], row["source"]))
    sources = defaultdict(set)
    for row in evidence:
        sources[row["accession"]].add(row["source"])
    for row in groups:
        accession = row["accession"]
        row["source_screened"] = accession in screened
        row["source_matches"] = ";".join(sorted(sources[accession]))
        row["shortlist_eligible"] = int(row["n_plates_confirmed"]) > 0 and not sources[accession]
    shortlist = [row for row in groups if row["shortlist_eligible"]]
    excluded = {row["accession"] for row in evidence}
    confirmed = {row["accession"] for row in groups if int(row["n_plates_confirmed"]) > 0}
    assert {row["accession"] for row in shortlist} == confirmed - excluded
    assert len({(row["accession"], row["source"]) for row in evidence}) == len(evidence)
    columns = [*original_columns, *ANNOTATIONS]
    write_rows(output_dir / "appended_groups.csv", columns, groups)
    write_rows(output_dir / "candidate_shortlist.csv", columns, shortlist)
    write_rows(output_dir / "source_matches.csv", list(evidence[0]), evidence)
    delivered = read_rows(output_dir / "appended_groups.csv")
    assert [{name: row[name] for name in original_columns} for row in delivered] == original
    assert {r["accession"] for r in read_rows(output_dir / "candidate_shortlist.csv")} == confirmed - excluded
    receipt = {
        "screened_groups": len(screened),
        "confirmed_groups": len(confirmed),
        "matches_by_source": dict(Counter(row["source"] for row in evidence)),
        "excluded_groups": len(excluded),
        "shortlist_groups": len(shortlist),
        "shortlist_by_class": dict(Counter(row["class"] for row in shortlist)),
        "overlapping_sources": {a: sorted(s) for a, s in sources.items() if len(s) > 1},
        "source_sha256": input_hashes,
        "bovine_construct_matcher": "peptide_search and extend_fasta._search_mass_equivalents, max_substitutions=2, from reference_gap.py",
        "bacterial_matcher": "all retained full-length zero I/L-normalized mismatch UHGP subjects, variants through depth 1",
        "bacterial_forward_groups": len({row["accession"] for row in bacterial if row["direction"] == "forward"}),
        "bacterial_reverse_groups": len({row["accession"] for row in bacterial if row["direction"] == "reverse"}),
        "bacterial_hit_coverage": "known taxa in retained search hits; subject examples may be capped",
        "bacterial_unmapped_genomes": len(unmapped_genomes),
    }
    (output_dir / "delivery_annotations.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Annotated {} groups; excluded {}; shortlist {}", len(groups), len(excluded), len(shortlist))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    typer.run(main)
