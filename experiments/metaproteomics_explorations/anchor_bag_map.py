"""Build and search the no-floor residual anchor-bag experiment.

The pattern population comes directly from prediction CSVs after the score and peptide-length
cuts, with no resolved-position floor. Exact hits from every source are subtracted before the
remaining searchable bag patterns are offered to the real and shuffled microbial catalogues.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import anchor_bag_search_streaming, is_searchable_pattern
from alphanovo.utils.predictions import count_resolved_positions
from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PREDICTIONS_DIR,
    _matched_norm_peptides,
    load_predictions,
)

app = typer.Typer(add_completion=False, help=__doc__)

PATTERN_TABLE_NAME = "pattern_manifest.csv"
PATTERN_MANIFEST_NAME = "pattern_manifest.json"
COMPLETION_SUFFIX = ".complete.json"
BAG_TOKEN = re.compile(r"\[[^\]]+\]")
SHARD_OUTPUT = re.compile(r"(?P<tag>.+)_shard_(?P<index>\d+)\.tsv")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict[str, str | int]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(path),
    }


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content)
    temporary.replace(path)


def ambiguity_bag_locations(pattern: str) -> list[str]:
    """Classify every bag occurrence by its mutually exclusive peptide location."""
    matches = list(BAG_TOKEN.finditer(pattern))
    locations: list[str] = []
    for match in matches:
        if match.start() == 0 and match.end() == len(pattern):
            locations.append("whole_peptide")
        elif match.start() == 0:
            locations.append("n_terminal")
        elif match.end() == len(pattern):
            locations.append("c_terminal")
        else:
            locations.append("internal")
    return locations


def _pattern_table(
    output_root: Path,
    predictions_dir: Path,
    min_score: float,
    min_length: int,
) -> pd.DataFrame:
    predictions = load_predictions(predictions_dir, min_score, min_length, min_resolved=0)
    exact_by_source = _matched_norm_peptides(output_root)
    exact_any = set().union(*exact_by_source.values())
    residual = predictions.loc[~predictions["norm"].isin(exact_any)].copy()
    residual = residual[residual["pattern"].str.contains("[", regex=False)]
    searchable = {pattern: is_searchable_pattern(pattern) for pattern in residual["pattern"].unique()}
    residual = residual[residual["pattern"].map(searchable)]

    grouped = residual.groupby("pattern", sort=True, as_index=False).agg(
        normalized_peptide=("norm", "first"),
        normalized_peptide_count=("norm", "nunique"),
        run_occurrence_count=("sample", "nunique"),
    )
    ambiguous = grouped.loc[grouped["normalized_peptide_count"].gt(1), "pattern"]
    if not ambiguous.empty:
        raise ValueError(f"pattern maps to multiple normalized peptides: {ambiguous.iloc[0]}")
    grouped["resolved_position_count"] = grouped["pattern"].map(count_resolved_positions)
    locations = {pattern: ambiguity_bag_locations(pattern) for pattern in grouped["pattern"]}
    grouped["bag_location_categories"] = grouped["pattern"].map(
        lambda pattern: json.dumps(locations[pattern], separators=(",", ":"))
    )
    grouped["bag_count"] = grouped["pattern"].map(lambda pattern: len(locations[pattern]))
    columns = [
        "normalized_peptide",
        "pattern",
        "resolved_position_count",
        "run_occurrence_count",
        "bag_count",
        "bag_location_categories",
    ]
    return grouped[columns].sort_values(["pattern", "normalized_peptide"], kind="stable").reset_index(drop=True)


@app.command()
def patterns(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = 0.9,
    min_length: int = 9,
    out: Path | None = None,
) -> None:
    """Write the deterministic no-floor residual pattern population and its provenance."""
    bag_dir = output_root / "matches" / "anchor_bag"
    patterns_path = out or (bag_dir / "patterns.txt")
    table_path = bag_dir / PATTERN_TABLE_NAME
    manifest_path = bag_dir / PATTERN_MANIFEST_NAME
    table = _pattern_table(output_root, predictions_dir, min_score, min_length)

    _atomic_text(patterns_path, "".join(f"{pattern}\n" for pattern in table["pattern"]))
    _atomic_text(table_path, table.to_csv(index=False, lineterminator="\n"))
    prediction_csvs = [_file_identity(path) for path in sorted(predictions_dir.glob("*_predictions.csv"))]
    if not prediction_csvs:
        raise FileNotFoundError(f"no prediction CSVs in {predictions_dir}")
    exact_tables = {
        source: _file_identity(output_root / "matches" / "rust" / f"{source}_hits.tsv")
        for source in ("microbial", "human", "contaminant")
    }
    manifest = {
        "schema": "anchor_bag_pattern_manifest/v1",
        "producer_digest": _sha256(Path(__file__)),
        "patterns_path": str(patterns_path.resolve()),
        "pattern_digest": _sha256(patterns_path),
        "pattern_count": len(table),
        "table_path": str(table_path.resolve()),
        "table_digest": _sha256(table_path),
        "prediction_population": {
            "path": str(predictions_dir.resolve()),
            "min_score": min_score,
            "min_length": min_length,
            "min_resolved": 0,
        },
        "prediction_csvs": prediction_csvs,
        "exact_source_tables": exact_tables,
        "counting_units": {
            "floor_denominator": "distinct patterns",
            "run_occurrence_count": "distinct sample/run labels per pattern",
            "bag_position_distribution": (
                "ambiguity bag occurrences across distinct offered patterns; one peptide can contribute multiple bags"
            ),
        },
    }
    _atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logger.info(f"no-floor residual patterns={len(table):,} -> {table_path}")


def _completion_path(out_tsv: Path) -> Path:
    return out_tsv.with_suffix(out_tsv.suffix + COMPLETION_SUFFIX)


def _search_identity(
    shard: Path,
    out_tsv: Path,
    source_label: str | None,
) -> tuple[str, str, str]:
    output_match = SHARD_OUTPUT.fullmatch(out_tsv.name)
    if output_match is None:
        raise ValueError(f"output must end in <tag>_shard_<index>.tsv: {out_tsv}")
    tag = output_match.group("tag")
    label = source_label or shard.parent.name
    arm = "decoy" if label.endswith("_decoy") or tag.endswith("_decoy") else "target"
    return tag, label, arm


@app.command()
def search(
    shard: Path,
    patterns_file: Path,
    out_tsv: Path,
    source_label: str | None = None,
    max_proteins_per_pattern: int | None = None,
) -> None:
    """Search one declared FASTA shard and atomically publish hits plus completion proof."""
    tag, label, resolved_arm = _search_identity(shard, out_tsv, source_label)
    pattern_manifest = json.loads((patterns_file.parent / PATTERN_MANIFEST_NAME).read_text())
    pattern_values = [line for line in patterns_file.read_text().splitlines() if line]
    if pattern_manifest.get("schema") != "anchor_bag_pattern_manifest/v1":
        raise ValueError("unsupported pattern manifest schema")
    if pattern_manifest.get("pattern_count") != len(pattern_values):
        raise ValueError("pattern manifest count does not match patterns.txt")
    pattern_digest = _sha256(patterns_file)
    if pattern_manifest["pattern_digest"] != pattern_digest:
        raise ValueError("patterns.txt does not match pattern_manifest.json")
    logger.info(f"{len(pattern_values):,} patterns; streaming {shard}")
    result = anchor_bag_search_streaming(
        pattern_values,
        [(shard, label)],
        max_proteins_per_pattern=max_proteins_per_pattern,
    )

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_tsv.with_name(f".{out_tsv.name}.{os.getpid()}.tmp")
    row_count = 0
    with temporary.open("w") as handle:
        handle.write("pattern\tcount\tprotein_id\tgenome\n")
        for pattern in sorted(result.pattern_to_proteins):
            count = result.pattern_to_count[pattern]
            for protein_id in sorted(result.pattern_to_proteins[pattern]):
                genome = protein_id.rsplit("_", 1)[0]
                handle.write(f"{pattern}\t{count}\t{protein_id}\t{genome}\n")
                row_count += 1
    output_digest = _sha256(temporary)
    completion = {
        "schema": "anchor_bag_shard_completion/v1",
        "input_pattern_digest": pattern_digest,
        "fasta_shard": _file_identity(shard),
        "source_label": label,
        "tag": tag,
        "arm": resolved_arm,
        "producer_digest": _sha256(Path(__file__)),
        "row_count": row_count,
        "output_digest": output_digest,
    }
    completion_path = _completion_path(out_tsv)
    completion_temporary = completion_path.with_name(f".{completion_path.name}.{os.getpid()}.tmp")
    completion_temporary.write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")
    temporary.replace(out_tsv)
    completion_temporary.replace(completion_path)
    logger.info(f"matched patterns={len(result.pattern_to_proteins):,}, rows={row_count:,} -> {out_tsv}")


if __name__ == "__main__":
    app()
