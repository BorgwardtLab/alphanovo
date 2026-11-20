"""Split matched NCBI protein sequences into independent numbering shards."""

import gzip
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

import typer
from loguru import logger

from experiments.plasma.ig_annotation.number_ncbi import _load_inputs, _match_records

app = typer.Typer(add_completion=False)


def _split_records(directory: Path, shards: int, observed_peptides: set[str]) -> list[dict]:
    counts, peptides = [0] * shards, [set() for _ in range(shards)]
    with ExitStack() as stack:
        outputs = [
            stack.enter_context(
                gzip.open(
                    directory / "shards" / str(index) / "matches.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
                )
            )
            for index in range(shards)
        ]
        for record in _match_records(directory / "matches.jsonl.gz", observed_peptides):
            index = int(record["sequence_id"], 16) % shards
            outputs[index].write(json.dumps(record, separators=(",", ":")) + "\n")
            counts[index] += 1
            peptides[index].update(record["matches"])
    return [
        {
            "matched_sequences": counts[index],
            "matched_peptides": len(peptides[index]),
        }
        for index in range(shards)
    ]


def _write_shard_manifests(directory: Path, matching: dict, summaries: list[dict]) -> list[str]:
    parent = directory / "match_manifest.json"
    outputs = []
    for index, summary in enumerate(summaries):
        shard = directory / "shards" / str(index)
        manifest = {
            **{key: value for key, value in matching.items() if key not in {"summary", "outputs"}},
            "inputs": [*matching["inputs"], str(parent.resolve())],
            "outputs": ["observations.tsv", "matches.jsonl.gz"],
            "observations_path": str((shard / "observations.tsv").resolve()),
            "matches_path": str((shard / "matches.jsonl.gz").resolve()),
            "reference_summary": matching["summary"],
            "summary": summary,
            "sharding": {
                "index": index,
                "shards": len(summaries),
                "rule": "int(sequence_id, 16) % shards",
                "parent_match_manifest": str(parent.resolve()),
            },
        }
        receipt = shard / "match_manifest.json"
        receipt.write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("observations.tsv", "matches.jsonl.gz", "match_manifest.json"):
            path = shard / name
            outputs.append(path.relative_to(directory).as_posix())
        logger.info("Shard {}: {}", index, summary)
    return outputs


@app.command()
def split(
    input_dir: Path = typer.Option(Path("output/ncbi_coverage"), exists=True, file_okay=False),
    shards: int = typer.Option(4, min=1, max=64),
) -> None:
    """Distribute complete matched sequences into independently writable inputs.

    Parameters
    ----------
    input_dir : pathlib.Path
        Completed match stage whose reference sequences should be split.
    shards : int
        Number of deterministic sequence shards.
    """
    if (input_dir / "manifest.json").exists() or (input_dir / "shards").exists():
        raise FileExistsError("Choose fresh shard outputs; completed analyses and existing shards are preserved")
    logger.remove()
    logger.add(sys.stdout)
    logger.add(input_dir / "split.log")
    matching, peptides = _load_inputs(input_dir)
    if matching["workflow"] != "uniprot":
        raise ValueError("Only the UniProt peptide workflow can be split")
    for index in range(shards):
        directory = input_dir / "shards" / str(index)
        directory.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(input_dir / "observations.tsv", directory / "observations.tsv")
    summaries = _split_records(input_dir, shards, peptides)
    if sum(summary["matched_sequences"] for summary in summaries) != matching["summary"]["matched_sequences"]:
        raise ValueError("Sharded sequence count differs from the completed matching manifest")
    outputs = _write_shard_manifests(input_dir, matching, summaries)
    receipt = {
        "kind": "ncbi_numbering_shards",
        "shards": shards,
        "rule": "int(sequence_id, 16) % shards",
        "inputs": [str((input_dir / "match_manifest.json").resolve())],
        "outputs": outputs,
        "summary": summaries,
    }
    (input_dir / "split_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    app()
