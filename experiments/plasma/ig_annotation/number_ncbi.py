"""Number and classify antibody domains in peptide-matched NCBI proteins."""

import gzip
import json
from itertools import batched
from pathlib import Path
from typing import Annotated

import typer
from anarcii import Anarcii
from anarcii.classifii import Classifii
from Bio.SeqIO.FastaIO import SimpleFastaParser

from experiments.plasma.ig_annotation.number_ig_regions import validate_numbering
from experiments.plasma.imgt import LOCUS_BY_CHAIN
from experiments.plasma.provenance.provenance_common import load_config

app = typer.Typer(add_completion=False)


def _set_domain_status(row: dict) -> None:
    row["locus"] = LOCUS_BY_CHAIN.get(row["chain_type"], "")
    if row["error"]:
        row.update(status="numbering_failed", reason=row["error"])
    elif not row["locus"]:
        row.update(status="numbering_failed", reason=f"unsupported_chain_type:{row['chain_type']}")
    elif row["domain_class"] == "tcr":
        row.update(status="rejected_tcr", reason="domain_classifier_called_tcr")
    elif row["domain_class"] == "antibody":
        row.update(status="accepted", reason="validated_antibody_domain")
    else:
        raise ValueError(f"Missing or invalid domain classification: {row['domain_id']}")


def _number_batch(records: tuple[dict, ...], numberer: Anarcii, classifier: Classifii) -> list[dict]:
    sequences = {row["sequence_id"]: row["sequence"] for row in records}
    assert len(sequences) == len(records)
    assert sequences
    invalid = {key: sorted(set(sequence) - set("ACDEFGHIKLMNPQRSTVWXY")) for key, sequence in sequences.items()}
    compatible = {key: sequence for key, sequence in sequences.items() if not invalid[key]}
    returned = numberer.number(compatible, scfv=True) if compatible else {}
    if not isinstance(returned, dict):
        raise TypeError("Expected in-memory ANARCII results; sequence batch exceeded serialization limit")
    for key, symbols in invalid.items():
        if symbols:
            returned[key] = {
                "numbering": None,
                "chain_type": "F",
                "score": 0,
                "query_start": None,
                "query_end": None,
                "scheme": "imgt",
                "error": f"Unsupported ANARCII residue symbols: {symbols}",
            }
    domains, represented = [], set()
    for identifier, raw in returned.items():
        parent = identifier.partition("-")[0]
        represented.add(parent)
        checked = validate_numbering(sequences[parent], raw)
        checked.update(
            sequence_id=parent,
            domain_id=identifier,
            numbered_sequence="".join(item["residue"] for item in checked["alignment"] if item["residue"] != "-"),
        )
        domains.append(checked)
    if represented != set(sequences):
        raise RuntimeError(f"ANARCII omitted input sequences: {sorted(set(sequences) - represented)}")
    classifiable = {
        row["domain_id"]: row["numbered_sequence"]
        for row in domains
        if not row["error"] and row["chain_type"] in LOCUS_BY_CHAIN
    }
    labels = (
        {identifier: label for label, group in classifier(classifiable).items() for identifier in group}
        if classifiable
        else {}
    )
    for row in domains:
        row["domain_class"] = labels.get(row["domain_id"], "not_classified")
        _set_domain_status(row)
    return domains


def _shard_path(directory: Path, task: int) -> Path:
    path = directory / "shards" / str(task) / "numbered_domains.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run(settings: dict, task: int) -> None:
    """Number matched sequences assigned to one deterministic hash partition.

    Parameters
    ----------
    settings : dict
        Resolved plasma configuration with the ``ncbi_archive`` section.
    task : int
        Hash partition to number, below ``ncbi_archive.shards``.
    """
    config = settings["ncbi_archive"]
    directory = Path(config["output_dir"])
    size = config["batch_size"]
    model = Anarcii(
        seq_type="antibody",
        mode="accuracy",
        batch_size=size,
        cpu=config["cpu"],
        ncpu=settings["workflow"]["stages"]["ncbi_number"]["cpus_per_task"],
        verbose=False,
        low_score_warn=False,
        return_logits=False,
    )
    classifier = Classifii(batch_size=size, device=model.device)
    with (
        (directory / "matched_sequences.fasta").open() as source,
        gzip.open(_shard_path(directory, task), "wt", compresslevel=1) as handle,
    ):
        records = (
            {"sequence_id": key, "sequence": sequence}
            for key, sequence in SimpleFastaParser(source)
            if int(key, 16) % config["shards"] == task
        )
        for batch in batched(records, size, strict=False):
            for domain in _number_batch(batch, model, classifier):
                handle.write(json.dumps(domain) + "\n")


@app.command()
def main(config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)], task: int) -> None:
    """Number one hash partition from a plasma configuration file."""
    run(load_config(config_path), task)


if __name__ == "__main__":
    app()
