"""Annotate retained source matches and export the source-filtered candidate shortlist."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config

ANNOTATIONS = ("source_screened", "source_matches", "shortlist_eligible")


def _query_variants(query_map: Path, expected: dict[str, str]) -> tuple[dict, dict]:
    """Read the recorded mass-equivalent queries and verify both seed populations."""
    queries = defaultdict(list)
    seeds = {}
    for row in pd.read_csv(query_map, sep="\t", dtype=str, keep_default_na=False).to_dict("records"):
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
    query_map: Path, hit_paths: list[Path], metadata: Path, expected: dict[str, str], genera: list[str]
) -> tuple[list[dict], set[str]]:
    """Keep every matched target genus and record genomes outside the taxonomy coverage."""
    if not hit_paths:
        raise FileNotFoundError("No retained UHGP hit tables supplied")
    queries, seeds = _query_variants(query_map, expected)
    lineage = pd.read_csv(metadata, sep="\t", dtype=str, keep_default_na=False).set_index("Genome").Lineage.to_dict()
    eligible = {
        genome
        for genome, taxon in lineage.items()
        if {part.removeprefix("g__") for part in taxon.split(";") if part.startswith("g__")}.intersection(genera)
    }
    matches = set()
    unmapped_genomes = set()
    for path in hit_paths:
        columns = ["query", "mismatches", "count", "names"]
        for chunk in pd.read_csv(path, sep="\t", names=columns, dtype=str, keep_default_na=False, chunksize=100_000):
            for query, _, _, names in chunk.loc[chunk.mismatches.eq("0")].itertuples(index=False, name=None):
                for protein in names.split(","):
                    genome = protein.split("_")[0]
                    if genome not in lineage:
                        unmapped_genomes.add(genome)
                    elif genome in eligible:
                        matches.update(
                            (accession, direction, depth, protein) for accession, direction, depth in queries[query]
                        )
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


def _reference_gap_matches(path: Path, expected: dict[str, str]) -> list[dict]:
    """Retain the recorded bovine and construct matches for the verified source population."""
    evidence = []
    for row in pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).to_dict("records"):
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


def main(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Preserve recorded source evidence and export exclusions using configured inputs."""
    cfg = load_config(config)["source_screen"]
    inputs = cfg["inputs"]
    package, analysis = inputs["package"], inputs["analysis"]
    blast_root, uhgp_metadata = inputs["blast_root"], inputs["uhgp_metadata"]
    output_dir = cfg["outputs"]["directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "source_matches.log")
    groups = pd.read_csv(package / "appended_groups.csv", dtype=str, keep_default_na=False).to_dict("records")
    original_columns = [name for name in groups[0] if name not in ANNOTATIONS]
    by_accession = {row["accession"]: row for row in groups}
    blast = {
        row["accession"]: row
        for row in pd.read_csv(analysis / "per_peptide.tsv", sep="\t", dtype=str, keep_default_na=False).to_dict(
            "records"
        )
        if row["direction"] == "forward"
    }
    screened = {row["accession"] for row in groups if row["class"] == "novel" and int(row["n_plates_confirmed"]) > 0}
    assert set(blast) == screened, "Source-screen query set differs from the current confirmed novel groups"
    assert all(blast[a]["sequence"] == by_accession[a]["sequence"] for a in screened)
    expected = {accession: by_accession[accession]["sequence"] for accession in screened}
    evidence = _reference_gap_matches(analysis / "reference_gap_per_group.tsv", expected)
    query_map = blast_root / "queries/query_map.tsv"
    hit_paths = sorted((blast_root / "reduced/uhgp100").glob("*.tsv"))
    bacterial, unmapped_genomes = _bacterial_matches(
        query_map, hit_paths, uhgp_metadata, expected, cfg["settings"]["genera"]
    )
    pd.DataFrame({"Genome": sorted(unmapped_genomes)}).to_csv(
        output_dir / "bacterial_unmapped_genomes.tsv", sep="\t", index=False
    )
    if unmapped_genomes:
        logger.warning("{} matched UHGP genomes lack taxonomy; their source remains unassigned", len(unmapped_genomes))
    pd.DataFrame(
        bacterial, columns=["accession", "sequence", "direction", "min_substitutions", "protein", "taxonomic_lineage"]
    ).to_csv(
        output_dir / "bacterial_source_hits.tsv",
        sep="\t",
        index=False,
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
    pd.DataFrame(groups, columns=columns).to_csv(output_dir / "appended_groups.csv", index=False)
    pd.DataFrame(shortlist, columns=columns).to_csv(output_dir / "candidate_shortlist.csv", index=False)
    pd.DataFrame(evidence).to_csv(output_dir / "source_matches.csv", index=False)
    summary = {
        "screened_groups": len(screened),
        "confirmed_groups": len(confirmed),
        "matches_by_source": dict(Counter(row["source"] for row in evidence)),
        "excluded_groups": len(excluded),
        "shortlist_groups": len(shortlist),
        "shortlist_by_class": dict(Counter(row["class"] for row in shortlist)),
        "overlapping_sources": {a: sorted(s) for a, s in sources.items() if len(s) > 1},
        "bovine_construct_matcher": "peptide_search and extend_fasta._search_mass_equivalents, max_substitutions=2, from reference_gap.py",
        "bacterial_matcher": "all retained full-length zero I/L-normalized mismatch UHGP subjects, variants through depth 1",
        "bacterial_forward_groups": len({row["accession"] for row in bacterial if row["direction"] == "forward"}),
        "bacterial_reverse_groups": len({row["accession"] for row in bacterial if row["direction"] == "reverse"}),
        "bacterial_hit_coverage": "known taxa in retained search hits; subject examples may be capped",
        "bacterial_unmapped_genomes": len(unmapped_genomes),
    }
    (output_dir / "source_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Annotated {} groups; excluded {}; shortlist {}", len(groups), len(excluded), len(shortlist))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    typer.run(main)
