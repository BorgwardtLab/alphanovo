#!/usr/bin/env python
"""Merge per-sample mutated-protein FASTAs into one deduplicated cohort FASTA.

Dedup key is (header id, sequence): the same variant recurring across patients
collapses to a single entry (like the ALPS merged database). The number of
samples carrying each entry is appended to the description as ``n_samples=N``.
"""

import os
import tempfile
from pathlib import Path

import typer
from Bio import SeqIO
from loguru import logger

app = typer.Typer(add_completion=False)


def read_manifest(path: Path) -> tuple[str, ...]:
    """Read a nonempty manifest whose sample names are unique path components."""
    samples = tuple(line.strip() for line in path.read_text().splitlines() if line.strip())
    if not samples:
        raise ValueError(f"sample manifest is empty: {path}")
    if len(samples) != len(set(samples)):
        raise ValueError(f"sample manifest contains duplicates: {path}")
    invalid = [sample for sample in samples if Path(sample).name != sample or sample in {".", ".."}]
    if invalid:
        raise ValueError(f"sample manifest contains invalid names: {invalid}")
    return samples


def manifest_fastas(in_dir: Path, manifest: Path, pattern: str) -> list[Path]:
    """Return nonempty FASTAs only when directory contents exactly match the manifest."""
    if not pattern.startswith("*") or pattern.count("*") != 1:
        raise ValueError(f"pattern must contain one leading '*': {pattern}")
    suffix = pattern[1:]
    samples = read_manifest(manifest)
    expected = {in_dir / f"{sample}{suffix}" for sample in samples}
    actual = set(in_dir.glob(pattern))
    missing = sorted(path.name for path in expected - actual)
    unexpected = sorted(path.name for path in actual - expected)
    if missing or unexpected:
        raise ValueError(f"FASTA set does not match {manifest}: missing={missing}, unexpected={unexpected}")

    files = [in_dir / f"{sample}{suffix}" for sample in samples]
    for path in files:
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"required sample FASTA is empty: {path}")
        records = list(SeqIO.parse(path, "fasta"))
        if not records or any(not record.id or not str(record.seq) for record in records):
            raise ValueError(f"required sample FASTA is not a nonempty FASTA: {path}")
    return files


def merge_fastas(files: list[Path], output: Path) -> int:
    """Merge validated sample FASTAs and atomically replace ``output``."""
    records = {}
    order = []
    counts = {}
    for fasta in files:
        sample = fasta.name.split("_mutated_peptide_sequences")[0]
        seen_in_file = set()
        for record in SeqIO.parse(fasta, "fasta"):
            key = (record.id, str(record.seq))
            if key not in records:
                records[key] = record
                order.append(key)
                counts[key] = set()
            if key not in seen_in_file:
                counts[key].add(sample)
                seen_in_file.add(key)

    out_records = []
    for key in order:
        record = records[key]
        record.description = f"{record.description} n_samples={len(counts[key])}"
        out_records.append(record)
    if not out_records:
        raise ValueError("cohort FASTA would contain no sequence")

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.")
    os.close(fd)
    temporary = Path(temporary_name)
    temporary.unlink()
    existing_mode = output.stat().st_mode & 0o777 if output.exists() else None
    try:
        count = SeqIO.write(out_records, temporary, "fasta")
        if count <= 0 or temporary.stat().st_size <= 0:
            raise ValueError(f"cohort FASTA is empty: {temporary}")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        if existing_mode is not None:
            temporary.chmod(existing_mode)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count


@app.command()
def main(
    in_dir: Path = typer.Option(..., "--in-dir", help="Directory of per-sample FASTAs."),
    manifest: Path = typer.Option(..., help="Exact expected sample names, one per line."),
    out: Path = typer.Option(..., help="Merged cohort FASTA."),
    pattern: str = typer.Option(
        "*_mutated_peptide_sequences.fasta",
        help="Glob for per-sample FASTAs to merge.",
    ),
) -> None:
    """Merge the manifest's sample FASTAs and atomically publish the cohort FASTA."""
    files = manifest_fastas(in_dir, manifest, pattern)
    count = merge_fastas(files, out)
    logger.info("merged {} manifest samples into {} unique mutated sequences in {}", len(files), count, out)


if __name__ == "__main__":
    app()
