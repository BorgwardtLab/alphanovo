"""Number and classify antibody domains in peptide-matched NCBI proteins."""

import csv
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from time import monotonic
from typing import Annotated

import typer
from anarcii import Anarcii
from anarcii.classifii import Classifii
from loguru import logger

from experiments.plasma.ig_annotation.number_ig_regions import validate_numbering

app = typer.Typer(add_completion=False)
LOCUS_BY_CHAIN = {"H": "IGH", "L": "IGL", "K": "IGK"}


def _numbering_metadata(options: dict) -> dict:
    return {
        "anarcii_version": version("anarcii"),
        "classifier": "bundled Classifii",
        "classifier_version": version("anarcii"),
        "scheme": "imgt",
        "mode": "accuracy",
        "seq_type": "antibody",
        "scfv": True,
        **options,
    }


def _load_numbering_cache(directory: Path, source: Path) -> tuple[dict, dict]:
    cache_path, manifest_path = source / "numbered_domains.jsonl.gz", source / "manifest.json"
    if cache_path.resolve() == (directory / "numbered_domains.jsonl.gz").resolve():
        raise ValueError("Numbering cache must be separate from current outputs")
    manifest = json.loads(manifest_path.read_text())
    if manifest["kind"] not in {"ncbi_imgt_numbering", "ncbi_imgt_coverage"} or manifest["workflow"] != "uniprot":
        raise ValueError("Require a completed UniProt NCBI numbering cache")
    for key, expected in _numbering_metadata({}).items():
        if manifest["numbering"][key] != expected:
            raise ValueError(f"Incompatible cached scientific numbering setting: {key}")
    cache = {}
    seen = set()
    with gzip.open(cache_path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            sequence_id = row["sequence_id"]
            if not re.fullmatch("[a-f0-9]{64}", sequence_id):
                raise ValueError(f"Invalid cached sequence identity: {sequence_id}")
            domain_id = row["domain_id"]
            _parent_sequence_id(domain_id, {sequence_id: ""})
            if domain_id in seen:
                raise ValueError(f"Duplicate cached domain: {domain_id}")
            seen.add(domain_id)
            cache.setdefault(sequence_id, []).append(row)
    if len(cache) != manifest["summary"]["matched_sequences"]:
        raise ValueError("Completed numbering cache omits matched sequences")
    logger.info("Loaded {} numbered sequences from completed cache {}", len(cache), source)
    return cache, {
        "manifest": str(manifest_path.resolve()),
        "numbering": manifest["numbering"],
        "loaded_sequences": len(cache),
        "policy": "Reuse exact sequence identities and validate domain reconstruction on current inputs; ignore source sequences absent from the new matches. Runtime device, threads and batch sizes may differ.",
        "inputs": [str(manifest_path.resolve()), str(cache_path.resolve())],
    }


def _load_inputs(directory: Path) -> tuple[dict, set[str]]:
    manifest = json.loads((directory / "match_manifest.json").read_text())
    peptides = set()
    with (directory / "observations.tsv").open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"workflow", "peptide", "plasma_donor"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("Observation table lacks workflow, peptide or plasma_donor")
        for row in reader:
            if row["workflow"] != "uniprot" or not re.fullmatch(r"Ind(?:[1-9]|1[0-8])", row["plasma_donor"]):
                raise ValueError(f"Unexpected observation workflow/donor: {row}")
            if not re.fullmatch("[A-Z]+", row["peptide"]):
                raise ValueError(f"Invalid literal peptide identity: {row['peptide']!r}")
            peptides.add(row["peptide"])
    if not peptides:
        raise ValueError("Require observed peptides")
    return manifest, peptides


def _match_records(path: Path, peptides: set[str]) -> Iterator[dict]:
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            identifier, sequence = row["sequence_id"], row["sequence"]
            if hashlib.sha256(sequence.encode("ascii")).hexdigest() != identifier:
                raise ValueError(f"Sequence identity mismatch: {path}:{line_number}")
            if identifier in seen:
                raise ValueError(f"Duplicate matched sequence: {identifier}")
            seen.add(identifier)
            if not row["matches"] or not set(row["matches"]) <= peptides:
                raise ValueError(f"Missing or unobserved peptide matches: {identifier}")
            for spans in row["matches"].values():
                if not spans:
                    raise ValueError(f"Empty peptide match spans: {identifier}")
                for method, start, end in spans:
                    if method not in {"exact", "il_equivalent", "mass_equivalent", "anchor_bag"}:
                        raise ValueError(f"Unknown matching method: {method}")
                    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(sequence):
                        raise ValueError(f"Invalid half-open target span: {identifier}:{start}:{end}")
            yield row


def _parent_sequence_id(domain_id: str, sequences: dict[str, str]) -> str:
    if domain_id in sequences:
        return domain_id
    match = re.fullmatch(r"([a-f0-9]{64})-([1-9][0-9]*)", domain_id)
    if match is None or match.group(1) not in sequences:
        raise ValueError(f"ANARCII returned an unknown domain identifier: {domain_id}")
    return match.group(1)


def _domain_labels(sequences: dict[str, str], classifier: Classifii) -> dict[str, str]:
    labels = {}
    if sequences:
        for label, group in classifier(sequences).items():
            if label not in {"antibody", "tcr"}:
                raise ValueError(f"Unexpected Classifii label: {label}")
            for identifier in group:
                if identifier in labels:
                    raise ValueError(f"Duplicate domain classification: {identifier}")
                labels[identifier] = label
        if set(labels) != set(sequences):
            raise ValueError("Classifii omitted or invented numbered domains")
    return labels


def _classify_domains(domains: list[dict], classifier: Classifii) -> None:
    sequences = {
        row["domain_id"]: row["numbered_sequence"]
        for row in domains
        if not row["error"] and row["chain_type"] in LOCUS_BY_CHAIN
    }
    started = monotonic()
    logger.info("Classifying {} reconstructed numbered domains", len(sequences))
    labels = _domain_labels(sequences, classifier)
    logger.info("Domain classification finished in {:.1f}s", monotonic() - started)
    for row in domains:
        row["domain_class"] = labels.get(row["domain_id"], "not_classified")
        _set_domain_status(row)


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
        raise ValueError(f"Missing or invalid cached domain classification: {row['domain_id']}")


def _validate_cached_domains(record: dict, domains: list[dict]) -> list[dict]:
    for row in domains:
        parent = _parent_sequence_id(row["domain_id"], {record["sequence_id"]: record["sequence"]})
        if row["sequence_id"] != parent:
            raise ValueError("Cached domain refers to a different matched sequence")
        raw = {
            "numbering": [((item["number"], item["insertion"]), item["residue"]) for item in row["alignment"]],
            "chain_type": row["chain_type"],
            "score": row["score"],
            "query_start": row["query_start"],
            "query_end": row["numbered_end_exclusive"],
            "error": row["error"],
            "scheme": "imgt",
        }
        checked = validate_numbering(record["sequence"], raw)
        if any(row[key] != value for key, value in checked.items()):
            raise ValueError(f"Cached numbering does not reconstruct original sequence: {row['domain_id']}")
        reconstructed = "".join(item["residue"] for item in checked["alignment"] if item["residue"] != "-")
        if reconstructed != row["numbered_sequence"]:
            raise ValueError(f"Cached domain sequence disagrees with its numbering: {row['domain_id']}")
        _set_domain_status(row)
    return domains


def _number_with_cache(
    batch: tuple[dict, ...], cache: dict, numberer: Anarcii, classifier: Classifii
) -> tuple[list, int]:
    cached = {
        record["sequence_id"]: _validate_cached_domains(record, cache.pop(record["sequence_id"]))
        for record in batch
        if record["sequence_id"] in cache
    }
    missing = tuple(record for record in batch if record["sequence_id"] not in cached)
    if missing:
        for domain in _number_batch(missing, numberer, classifier):
            cached.setdefault(domain["sequence_id"], []).append(domain)
    ordered = [domain for record in batch for domain in cached[record["sequence_id"]]]
    return ordered, len(batch) - len(missing)


def _number_batch(records: tuple[dict, ...], numberer: Anarcii, classifier: Classifii) -> list[dict]:
    sequences = {row["sequence_id"]: row["sequence"] for row in records}
    assert len(sequences) == len(records)
    assert sequences
    invalid = {key: sorted(set(sequence) - set("ACDEFGHIKLMNPQRSTVWXY")) for key, sequence in sequences.items()}
    compatible = {key: sequence for key, sequence in sequences.items() if not invalid[key]}
    started = monotonic()
    logger.info(
        "Starting ANARCII on {} matched sequences ({} longer than 200 residues; {} unsupported alphabets)",
        len(compatible),
        sum(len(sequence) > 200 for sequence in compatible.values()),
        len(sequences) - len(compatible),
    )
    returned = numberer.number(compatible, scfv=True) if compatible else {}
    logger.info("ANARCII call finished in {:.1f}s", monotonic() - started)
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
        parent = _parent_sequence_id(identifier, sequences)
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
    _classify_domains(domains, classifier)
    return domains


def _process(  # noqa: PLR0913
    directory: Path,
    peptides: set[str],
    numberer: Anarcii,
    classifier: Classifii,
    sequence_batch_size: int,
    cache: dict,
) -> dict:
    counts = Counter(matched_sequences=0)
    started = monotonic()
    records = _match_records(directory / "matches.jsonl.gz", peptides)
    with gzip.open(directory / "numbered_domains.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as output:
        for index, batch in enumerate(batched(records, sequence_batch_size, strict=False), 1):
            domains, reused = _number_with_cache(batch, cache, numberer, classifier)
            accepted = set()
            for domain in domains:
                output.write(json.dumps(domain, separators=(",", ":")) + "\n")
                counts[f"domains_{domain['status']}"] += 1
                if domain["status"] == "accepted":
                    accepted.add(domain["sequence_id"])
                    counts[f"domains_{domain['locus']}"] += 1
                    counts["accepted_domains_score_le_25"] += domain["score"] <= 25
            counts["matched_sequences"] += len(batch)
            counts["sequences_reused"] += reused
            counts["sequences_numbered"] += len(batch) - reused
            counts["sequences_accepted"] += len(accepted)
            counts["sequences_failed_or_rejected"] += len(batch) - len(accepted)
            logger.info(
                "Batch {}: {} sequences, {} accepted; {:.1f}s elapsed",
                index,
                counts["matched_sequences"],
                counts["sequences_accepted"],
                monotonic() - started,
            )
    counts["sequences_cache_unused"] = len(cache)
    return counts


def _write_manifest(
    directory: Path,
    matching: dict,
    summary: dict,
    options: dict,
    numbering_cache: dict | None = None,
) -> None:
    inputs = [*matching["inputs"], str((directory / "match_manifest.json").resolve())]
    inputs.extend(str((directory / name).resolve()) for name in ("observations.tsv", "matches.jsonl.gz"))
    manifest = {
        "kind": "ncbi_imgt_numbering",
        "reference_fasta": matching["reference_fasta"],
        "reference_accessions_path": matching["reference_accessions_path"],
        "numbering_files": [str((directory / "numbered_domains.jsonl.gz").resolve())],
        "workflow": "uniprot",
        "inputs": inputs,
        "outputs": ["numbered_domains.jsonl.gz"],
        "summary": summary,
        "matching": matching,
        "numbering": _numbering_metadata(options),
        "definitions": {
            "population": "Literal UniProt-workflow peptides and donor observations recorded by match_manifest.json.",
            "matching": "Number all matched reference proteins from the input sequence records.",
            "domains": "Every returned H/K/L domain reconstructing the original protein slice, classified as antibody from its numbered domain sequence. Unsupported chain tokens are explicit numbering failures. TCR classifications are rejected; low scores remain recorded with no extra cutoff.",
            "limits": "ANARCII requires at least 50 non-insertion numbered residues and antibody score >=15. SCFV detection applies only to proteins longer than 200 residues, uses score >20 and heuristic windows up to 180 residues; all returned domains are retained, but detection is not proven exhaustive. Classifii distinguishes antibody from TCR and has no non-antibody class.",
        },
    }
    if numbering_cache is not None:
        inputs.extend(numbering_cache["inputs"])
        manifest["numbering_cache"] = numbering_cache
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


@app.command()
def run(  # noqa: PLR0913
    *,
    input_dir: Path = typer.Option(Path("output/ncbi_coverage"), exists=True, file_okay=False),
    batch_size: int = typer.Option(256, min=1),
    sequence_batch_size: int = typer.Option(2048, min=1, max=16384),
    cpu: Annotated[bool, typer.Option("--cpu/--no-cpu")] = False,
    ncpu: int = typer.Option(4, min=1),
    numbering_cache: Path | None = typer.Option(None, exists=True, file_okay=False),
) -> None:
    """Number and classify domains in each matched NCBI reference protein.

    Parameters
    ----------
    input_dir : pathlib.Path
        Matched inputs and destination for numbered domains and their manifest.
    batch_size : int
        ANARCII and Classifii inference batch size.
    sequence_batch_size : int
        Maximum whole matched sequences retained for one numbering call.
    cpu : bool
        Force CPU inference within the SLURM allocation.
    ncpu : int
        Number of CPU threads used by ANARCII.
    numbering_cache : pathlib.Path, optional
        Completed numbering shard containing manifest.json and numbered_domains.jsonl.gz.
        Reuse validated domains by exact sequence identity despite changed matches,
        ordering or runtime device/threads. Only missing sequences need numbering.
    """
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit numbering with sbatch; model inference must run in a SLURM allocation")
    if (input_dir / "manifest.json").exists():
        raise FileExistsError(f"Completed analysis already exists: {input_dir / 'manifest.json'}")
    logger.remove()
    logger.add(sys.stdout)
    logger.add(input_dir / "numbering.log")
    matching, peptides = _load_inputs(input_dir)
    options = {
        "batch_size": batch_size,
        "sequence_batch_size": sequence_batch_size,
        "cpu": cpu,
        "ncpu": ncpu,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    cache, cache_receipt = ({}, None) if numbering_cache is None else _load_numbering_cache(input_dir, numbering_cache)
    numberer = Anarcii(
        seq_type="antibody",
        mode="accuracy",
        batch_size=batch_size,
        cpu=cpu,
        ncpu=ncpu,
        verbose=False,
        max_seqs_len=sequence_batch_size,
        low_score_warn=False,
        return_logits=False,
    )
    classifier = Classifii(batch_size=batch_size, device=numberer.device)
    summary = _process(
        input_dir,
        peptides,
        numberer,
        classifier,
        sequence_batch_size,
        cache,
    )
    if summary["matched_sequences"] != matching["summary"]["matched_sequences"]:
        raise ValueError(f"Numbering omitted matched sequences in {input_dir}")
    logger.info("Completed NCBI numbering: {}", summary)
    _write_manifest(input_dir, matching, summary, options, cache_receipt)


if __name__ == "__main__":
    app()
